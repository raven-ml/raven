(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Ordering a kernel into a list of instructions.

    A kernel is a graph under a sink, and a program runs its nodes one after
    another. A loop is an {!Op.End} or an {!Op.Backedge} closing one range, its
    second source: its body runs inside the range, and whatever follows it runs
    after. Before a kernel is linearized its loops are made explicit, in two
    steps: each {!Op.End} is split to close one range ({!pm_split_ends}), and
    the loops that share an enclosing loop are chained, each range after the
    loop it must follow ({!add_control_flow}). {!linearize} then lists the nodes
    in a topological order, as close as it can to an ideal one.

    A branch that gives a value ({!Isa.gives_value}) is an operation. It is
    chained to nothing, and runs where what reads its value needs it. *)

(** {1:order Linearizing} *)

val linearize : Ops.t -> Ops.t list
(** [linearize sink] is the nodes [sink] reaches outside the bodies of its calls
    ({!Ops.toposort}[ ~calls:Skip]), each after its sources, [sink] last.

    Among the topological orders, it takes the one closest to the ideal order,
    which sorts nodes by, in turn:

    - their depth, the number of ranges ({!Ops.val-ranges}) and of branches they
      run inside: a loop's body comes after the nodes around the loop, so that
      work leaves the loops it does not need, and a node before a loop stays
      before it when the loop runs no time;
    - their kind: parameters first, by slot; then buffers in registers, buffers
      in memory, loop ends ({!Op.End} and {!Op.Backedge}), loads, the other
      nodes, stores, and ranges last;
    - their structure ({!Ops.compare_structure}), if {!Setting.tuple_order}
      holds: copies of one computation, as the lanes of an unrolled loop, are
      then listed operation by operation;
    - their position in {!Ops.toposort}.

    A node also runs inside a branch ({!Isa.is_branch}) it does not depend on if
    all its readers do, so that a kernel which skips the branch does not compute
    it. It is then listed after the branch starts. Buffers and the nodes that an
    {!Op.After} orders others after run where their sources say.

    The list is built from its end: starting with [sink], each step places the
    node latest in the ideal order among those whose consumers are all placed.

    Under {!Setting.debug_linearize}, each node is printed on standard output
    with its position, operation, ranges and priority. *)

val by_need : threads:int -> Isa.t -> Ops.t list -> Ops.t list
(** [by_need ~threads isa lines] is [lines], instructions of [isa], where each
    node comes after its sources, in an order that holds few values at once. A
    branch that gives a value ({!Isa.gives_value}) counts as one line, which
    reads what its lines read of others, and its own lines are put in order by
    the same rule. Other ranges, the ends of loops and branches and the sink
    keep their places, and each line stays between the same two of them. There,
    a line that no other reads comes right after what computes it, in the order
    of [lines], and of the sources of a line the one whose computation holds the
    most values is computed first (R. Sethi and J. D. Ullman,
    {e The Generation of Optimal Code for Arithmetic Expressions}, JACM 17(4),
    1970). That orders stores too, so a row may be stored from its end. A buffer
    comes before the other lines: a register may hold its value when the list
    starts.

    Any other order that matters must be in [lines] as sources: that one store
    of a place comes after another, a load or a register's read before the store
    that replaces what it reads, or a load before a barrier
    ({!Order.loads_first}). Lines that no source orders may change places.

    So listed, chains come one after another. A processor that starts other
    instructions while one waits holds only the chain it waits for if chains are
    long, and starts late those of the chains it does hold that come last. Where
    [isa] states that it {{!Isa.type-pace}holds} [held] instructions and starts
    [starts] of them a cycle, chains are listed beside each other. Each line has
    a cycle by which it ends, where every chain runs at its latencies: a line
    that no other reads ends as soon as it can, and any other as late as that
    allows. Its last cycles are the [held / starts] before that one, in which
    the processor starts all it holds. Of the lines to list between two bounds,
    the first are taken until they and what computes them have [held]
    instructions that end in those last cycles, or until all are. What else they
    need, which ends before, is listed first, by the same rule, what must end
    first before the rest. Then they and what is left of their computation are
    listed by time, or by need, as above.

    By time, the lines with no cycle to spare come by the cycle by which they
    end, and any other, or one that can start at once, where it is read. The
    instructions of type [Void] but compares, as stores, come in one of two
    orders: that by need, or that in which each line would follow its sources,
    those taken as they stand. By the second, a group's stores keep the group's
    order: upwards for a row that it lists so. Of the lists by time with the
    second, by time with the first and by need, the first is taken of which the
    fewest reads find their value outside of the registers.

    Where [isa] states that a thread {{!Isa.type-pace}waits}, the list by need
    between two bounds is taken too unless some of its reads find their value
    outside, and fewer do of another. In that one, a line may come before what
    it is computed for: one that is the last to read a register, and after which
    no more are held than before it. Of those lines and the ones that no other
    reads, the one after which the fewest registers are held comes next, with
    what computes it.

    These reads are counted as if each {{!Isa.type-file}file} kept what lines
    name last. What a line reads or writes is in a register after it. If more
    registers are held than a thread has of the file in a workgroup of
    [threads], the value named longest ago goes outside, and stays there until a
    line reads it, though registers become free. A register of several units is
    one value, read as many times as it has units, unless a line names a part of
    it: then each unit is one. A value that is outside after the lines counts as
    one read more. The count goes on from one group of lines to the next, so
    that a group finds what the lines before it left; it starts anew for the
    lines of a branch that gives a value, whose order leaves out what is held
    around them. Which registers are held is as {!by_wait} says.

    Raises [Invalid_argument] if a line reads what only a branch that gives a
    value computes. May raise it if a line reads a register written by a line
    that it doesn't depend on. *)

val by_wait : workgroups:int -> threads:int -> Isa.t -> Ops.t list -> Ops.t list
(** [by_wait ~workgroups ~threads isa lines] is [lines], instructions of [isa]
    each after its sources, in an order that waits less in a launch of
    [workgroups] of [threads] threads, or [lines] unless [isa] states that a
    thread {{!Isa.type-pace}waits}. Where the next line would wait for what it
    reads, the first that would not, and whose registers fit as below, comes up
    in its place. What an access of memory loads is there a latency after the
    accesses listed before it have left the way free ({!Isa.type-pace}).

    Of the lines that could come next, the first that reads a source the line
    before it {{!Isa.type-pace}kept}, which costs nothing, comes before any
    other.

    A line comes up only if nowhere, from its new place to its old one, a
    {{!Isa.type-file}file} then has more registers held than before and more
    than a thread may hold: what it has of the file, or less where fewer of the
    launch's groups of threads would then run at once than with [lines]
    ({!Isa.type-pace}), but no less than [lines] hold where they hold the most.
    If a thread then waits while a line that would not wait lacks registers of a
    file that has more of them, [lines] are listed again, a thread holding up to
    all that the files have. That list is taken if no line lacks registers of
    such a file in it. Fewer groups then run at once.

    A register is held after a line if a path from there reads it before it
    writes it: past a branch or through it, and from the end of a loop to its
    next trip or out of it. An instruction reads its sources, and those of the
    lines listed again right before it ({!Isa.listed_again}). What the line
    takes is counted on top of what each line that it passes held before, so a
    register that it would have freed counts until its old place.

    A branch that gives a value counts as one line, as for {!by_need}, whose
    value can be read once its instructions have started. Its own lines are put
    in order by the same rule, within what a thread may hold of the whole list:
    the registers held across the branch are not counted there, nor is what it
    holds inside for a line that passes it.

    Ranges, the ends of loops and branches and the sink keep their places, and
    each line stays between the same two of them, where the wait for what an
    earlier line computed is taken to be over. Between two of them, the
    instructions of type [Void] but compares, which are there for their effects,
    keep their order. Any other order must be in [lines] as sources, as for
    {!by_need}.

    Raises [Invalid_argument] as {!by_need} does. *)

val order : workgroups:int -> threads:int -> Isa.t -> Ops.t list -> Ops.t list
(** [order ~workgroups ~threads isa lines] is {!by_wait} of {!by_need} of
    [lines], what its instructions name being found once for both. *)

(**/**)

(* For tests. [most_held ~threads isa lines] is the most units of each file of
   [isa] that are held after one of [lines], as {!by_wait} counts them.
   [reads_outside ~threads isa ~lines order] is how many reads of [order], one
   of [lines], find their value outside of the registers, as {!by_need} counts
   them. Of the values that one line reads, or writes, it names last the one
   that [lines] defines first. *)

val most_held : threads:int -> Isa.t -> Ops.t list -> int list

val reads_outside :
  threads:int -> Isa.t -> lines:Ops.t list -> Ops.t list -> int

(**/**)

(** {1:alone Work of one reader} *)

val uses : Ops.t list -> Ops.t -> int
(** [uses nodes u] is how many sources of [nodes] are [u], but for the bodies of
    calls. Apply it to [nodes] once: the application makes the table that it
    reads. *)

val read_only_by :
  stays:(Ops.t -> bool) -> uses:(Ops.t -> int) -> Ops.t list -> Ops.Nodes.t
(** [read_only_by ~stays ~uses us] is [us] and each other node whose {!uses}, of
    which it has some, are all by nodes of the set: what computes for [us]
    alone. It takes time in proportion to the sources of the set's nodes.

    [stays u] excludes [u], and what [u] computes from with it. Having one
    reader does not make an effect its reader's alone: what a store leaves is
    there for later trips and after the kernel. *)

(** {1:cfg Chaining loops} *)

val add_control_flow : Ops.t -> Ops.t
(** [add_control_flow sink] is [sink] with its loops chained in the order they
    run. Each range has one end. A loop is nested in the first loop, in
    {!Ops.toposort}'s order, whose range it runs inside ({!Ops.val-ranges}), or
    in the sink if there is none. A branch that gives a value
    ({!Isa.gives_value}) follows none of the others: its range runs after that
    of the loop it is nested in, and otherwise after what it tests alone. The
    order of a load in it and a store is a dependence by then
    ({!Order.loads_first}). That of two stores to memory is not, and one in such
    a branch would lose its turn. The other loops nested in the same one are its
    children, ordered by the number of their siblings each depends on, fewest
    first, then in the order {!Ops.toposort}[ ~calls:Skip] of [sink] meets them.
    Each child runs after the one before it; the first child of a loop runs
    inside the loop's range, and the first child of the sink runs first. A range
    runs after the loop or range before it by an {!Op.After} of that loop or
    range around its bound.

    Raises [Invalid_argument] if a range would run after a loop that depends on
    the range, as where two ends that follow each other close one. *)

val pm_split_ends : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_split_ends] rewrites an {!Op.End} of [u] into nested ends of one range
    each around [u], in the order of {!Ops.closed_ranges}. An {!Op.End} closing
    no range is [u]. *)
