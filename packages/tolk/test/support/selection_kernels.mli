(** Kernels for the suites of instruction sets ({!Tolk.Renderer.t.isa}).
    Together they reach every choice a selection makes: each operation on each
    type in scalars and in vectors of every length, lanes in every arrangement,
    and the shapes of loops, accesses and registers that kernels have. *)

open Tolk

(** {1:values Values} *)

val of_int : Dtype.t -> int -> Dtype.value
(** [of_int dt n] is [n] as [dt] ({!Dtype.truncate}). *)

val every : Dtype.t list
(** [every] is the types of a host's elements. *)

val edges : Dtype.t -> Dtype.value list
(** [edges dt] is values of [dt] at which an operation may go wrong: its bounds
    and their neighbours, zeros, subnormals, infinities and NaNs, and the bounds
    of the integers a float converts to. *)

val plain : Dtype.t -> Dtype.value list
(** [plain dt] is values of [dt] at which nothing but the arithmetic is tested:
    a sum or product of two needs rounding where [dt] is a float, and none of
    them is far from another. *)

(** {1:builders Building kernels} *)

val range : ?axis:int -> int -> Ops.t
(** [range n] is the loop of [n] steps, of number [axis], which is [0] by
    default. *)

val buffer : int -> int -> Dtype.t -> Ops.t
(** [buffer slot n dt] is the parameter [slot], [n] elements of [dt]. *)

val at : Ops.t -> Ops.t -> Ops.t
(** [at buf i] is the element [i] of [buf]. *)

val i32 : int -> Ops.t
(** [i32 n] is [n] as {!Dtype.Int32}. *)

val upcast : int -> int -> Opt.t
(** [upcast axis amount] computes [amount] steps of the loop [axis] at once, as
    lanes. *)

val sink : ?opts:Opt.t list -> string -> Ops.t list -> Ops.t
(** [sink ~opts name effects] is the kernel [name] of [effects], with [opts] its
    optimisations, none by default. *)

val no_integers : float list
(** [no_integers] is the infinities, a NaN and a float between two integers. *)

val constant_of : float -> Dtype.t -> Ops.t
(** [constant_of x dt] is the constant [x] converted to [dt]. *)

(** {1:operations One operation} *)

type source = {
  dt : Dtype.t;
  values : Dtype.value list;
  any : bool;  (** Whether any other value of [dt] is one too. *)
}
(** The type for an operand: the values its result is stated for. *)

type computation = {
  name : string;
  sources : source list;
  build : Ops.t list -> Ops.t;  (** The result, given an element of each. *)
}
(** The type for what a kernel computes of one element of each source. *)

val changes : (string * (Ops.t -> Ops.t -> Ops.t)) list
(** [changes] is operations on [x] and [y] that a thread may do over the
    register of [x], each named by its formula. *)

val computations : computation list
(** [computations] is every operation on every type, and the pairs of them that
    an instruction may compute at once. *)

val steps : int
(** [steps] is the elements of each source of {!one}. *)

val widths : int list
(** [widths] is the lanes that {!one} is asked for. *)

val stored : int -> int
(** [stored width] is the elements that {!one} stores: the greatest multiple of
    [width] up to {!steps}. *)

val one : ?threads:int -> computation -> int -> Ops.t
(** [one ~threads c width] is the kernel that stores [c] of each of the first
    [stored width] elements of the buffers 1 and on in the buffer 0, [width] at
    a time, [threads] threads of a group sharing them. [threads] defaults to [1]
    and divides [stored width / width]. *)

(** {1:lanes Lanes} *)

(** The type for a lane of a vector to make: one of the first or the second of
    two vectors of 32 bytes, or a constant. *)
type lane = First of int | Second of int | Constant of int

type arrangement = {
  dt : Dtype.t;
  lanes : lane list;
  whole : bool;  (** Whether the kernel reads the two vectors whole too. *)
}
(** The type for vectors to make. *)

val held : Dtype.t -> int
(** [held dt] is the lanes of a vector of 32 bytes. *)

val patterns : Dtype.t -> arrangement list
(** [patterns dt] is the arrangements that kernels have: a run, one lane in
    each, every other one, two vectors' lanes in turn, any half of one and any
    of another, the pairs of two, lanes of two in no order, a column of rows of
    3 or 5 lanes, alone or beside a constant, and lanes in their places beside
    constants. *)

val ends_within_a_half : arrangement list
(** [ends_within_a_half] is halves of a vector, each followed by fewer lanes
    than a half, which start within one: lanes 0, 1 and 3 of 4, 0 to 3, 5 and 6
    of 8, and lanes 2 and 3 beside lane 1 of another vector. *)

val gathers : ?n:int -> arrangement -> Ops.t
(** [gathers ~n a] is the kernel that stores the opposite of each lane of [a] in
    the buffer 0. The vectors are the buffers 1 and 2, of [n] lanes, which is
    [held a.dt] by default. *)

(** {1:kernels Kernels of more} *)

type kernel = {
  name : string;
  sink : Ops.t;
  sizes : (int * Dtype.t * int) list;
      (** The slot, the type and the length of each buffer that the kernel
          reads. *)
}
(** The type for kernels. *)

val kernels : kernel list
(** [kernels] is kernels whose lanes are stated: products by tiles, values held
    at once, gated and interleaved accesses, sums of rows, and selections by
    comparisons of other widths. *)

val counts_a_long_length : kernel
(** [counts_a_long_length] is, for the element [x] of an int8 buffer 1, a loop
    of [2{^26} min(x, 0) + 3] trips, a length of 64 bits, or of none where that
    is negative. Each trip stores its count in the int32 buffer 0. *)

val stored_nowhere : summed:bool -> Dtype.t -> int -> kernel
(** [stored_nowhere ~summed dt n] stores [n] constants of [dt], or sums if
    [summed], where the maximum of a count and a float is negative, which is
    nowhere. *)

val product : height:int -> width:int -> kernel
(** [product ~height ~width] is the product of two matrices of floats, [height]
    rows and [width] columns at a time. *)

val launches : kernel list
(** [launches] is launches of members that a renderer compiles as programs, the
    smallest first: one of one workgroup; one whose workgroups and threads are
    along three axes; two of one kernel, which read one buffer; one whose loop
    counts in 64 bits, before another; and the two with three whose workgroups
    are of other counts and threads. *)

val elementwise : int -> kernel
(** [elementwise n] is, for each of [n] float32 elements, the product of those
    of the buffers 1 and 2, rounded, plus that of the buffer 3, on a GPU's
    threads: 4 elements for each, in workgroups of 32. *)

val first : Dtype.t -> kernel
(** [first dt] stores the one element of the buffer 1, plus one, in the buffer
    0. No index is added to either address. *)

val polynomials : Dtype.t -> int -> kernel
(** [polynomials dt n] is the sums of 16 products for each of [n] elements,
    whose lanes are left to the optimiser, as those of the next two. *)

val places : Dtype.t -> int -> kernel
(** [places dt n] is the numbers from 7 on, as [dt]. *)

val rows_plus_column : Dtype.t -> int -> int -> kernel
(** [rows_plus_column dt rows n] is each row of [n] elements plus one of a
    column. *)

val total : ?least:bool -> ?n:int -> Op.t -> Dtype.t -> kernel
(** [total op dt] is all [n] elements of a buffer combined by [op], or, if
    [least], the complement of their complements combined. [n] defaults to [64],
    which are read 8 at once; the lanes of any other are left to the optimiser.
    [least] defaults to [false]. *)

val transposed : Dtype.t -> side:int -> int -> kernel
(** [transposed dt ~side n] is [n] squares of [side] rows of [side] elements,
    each stored with its columns as rows, a square at a time. *)

val norms_of_rows : Dtype.t -> width:int -> int -> kernel
(** [norms_of_rows dt ~width n] is the squared norms of [n] rows of [width]
    elements, 32 bytes of norms at a time. *)

val spaced_rows : Dtype.t -> int -> kernel
(** [spaced_rows dt rows] is [rows] rows of 8 products, those of one factor and
    of the result apart from each other in their buffers. *)

val small_matrices : Dtype.t -> int -> kernel
(** [small_matrices dt n] is [n] matrices of 2 by 2, each row times 1 more than
    its place, whose rows stand before the matrices in the kernel. *)

val marked_rows : Dtype.t -> int -> kernel
(** [marked_rows dt rows] is [rows] rows of 8 products and a mark for each. The
    lanes of a row are together in the products and far apart in the marks, and
    those of a column are nearer in the marks. *)

val copied : Dtype.t -> int -> kernel
(** [copied dt n] is the copy of the [n] elements of a buffer. *)

val loops_of_rows : ?ends:int -> Dtype.t -> int -> kernel
(** [loops_of_rows ~ends dt n] copies each of 3 rows of [n] elements, plus one,
    by a loop of the kernel's own, which an end of its own closes, or the rows'
    if [ends] is [1] (defaults to [2]). *)

val stored_twice : Dtype.t -> int -> kernel
(** [stored_twice dt n] stores two elements a trip, the second of which the next
    trip stores over. *)

val two_widths : int -> kernel
(** [two_widths n] stores [n] bytes and [n] {!Tolk.Dtype.Int64}, one more than
    others, by one loop. *)

val greatest_of_rows : int -> kernel
(** [greatest_of_rows n] is the greatest integer of each of [n] rows, which a
    loop of its own computes, as the float of its bits, and 2 where that is
    below 2 or a NaN. *)

val statuses : Dtype.t -> int -> kernel
(** [statuses dt n] is which of [n] statuses are still [-1] once one is [0]
    where a first flag is set and [4] where a second is. *)

val extreme_and_test : least:bool -> int -> kernel
(** [extreme_and_test ~least n] is the greatest of whether each of two columns
    of [n] is set, or the least if [least], and whether that is 0. *)

val selected_by_two : readers:int -> Dtype.t -> kernel
(** [selected_by_two ~readers dt] is the sum of [readers] selections by one
    condition, that a float64 is below 3 and a [dt] below 5. *)

val folded : kernel list
(** [folded] is kernels whose stores read what they write, exchange rows, are
    gated by their own selection or store nowhere, or of which lanes or loops
    fold away. *)

type side =
  | Below
  | Above
  | At_most  (** The type for how the numbers of a gate compare with one. *)

val gated_rows : side -> Dtype.t -> kernel
(** [gated_rows side dt] is rows of 7 added to others where an element of a
    column of 6 is on [side] of 3, and 1 stored where another element is on that
    side of 5 and not 2. *)

val ordered_floats : kernel list
(** [ordered_floats] is kernels that store whether each float of one buffer is
    at most that of another, or whether it is not. *)

val chosen : kernel list
(** [chosen] is such kernels of lengths beside the multiples of a vector's. *)

val in_order : kernel list
(** [in_order] is loops of which a trip reads or stores what another trip
    stores, or that store two buffers or read their own sum. They write what
    {!Interpreter.run} computes. *)

val countings : (string * Dtype.t * (Ops.t -> Ops.t) * (int * int) list) list
(** [countings] is loops that add one to the buffer 0 while a comparison holds
    of it: their names, types, comparisons, and what they leave of a value. *)

val counting : string * Dtype.t * (Ops.t -> Ops.t) * (int * int) list -> Ops.t
(** [counting c] is the kernel of the loop [c]. *)

val counted_each_step : times:int -> int -> Ops.t
(** [counted_each_step ~times n] starts a register at the element of the buffer
    1, again at each of [n] steps, counts it up until it is 5, then until 10,
    and so [times] times, by 1 at least each time, and stores it in the element
    of the buffer 0 of the step. The heuristic optimises it. *)

val summed_in_lanes : (string * Ops.t * (int list -> int list)) list
(** [summed_in_lanes] are kernels that reduce in lanes, each named for what it
    reduces or for what reads the result. The buffer 1 holds 8 values, of which
    the function of each gives what the kernel leaves in the buffer 0. *)

val overwritten : threads:int -> again:bool -> Ops.t
(** [overwritten ~threads ~again] runs 8 steps, in groups of [threads]. Each
    group's first element of the buffer 1 is read back from shared memory by all
    its threads, before each stores its own element of the buffer 2 over what it
    stored. A step stores in the buffer 0 what it read, less what it then reads
    at that place if [again]. *)

val leaving : threads:int -> held:int -> Ops.t
(** [leaving ~threads ~held] is a kernel of 8 steps, shared by [threads] threads
    of a group, that leave a loop after different trips. The step [i] counts up
    from the element [i] of the buffer 1, once at least and until 10, sums on
    each trip the count times each of its [held] elements of the buffer 2, from
    [i * held] on, and stores in the buffer 0 that sum, its elements and its
    last count, added. *)

val counting_apart : threads:int -> held:int -> Ops.t
(** [counting_apart ~threads ~held] is a kernel of 8 steps, shared by [threads]
    threads of a group. The step [i] runs 3 times, counted by [r], a loop of as
    many trips as the element [i] of the buffer 1, counted by [j]. A trip adds
    [j] and, for each [x] of the step's [held] elements of the buffer 2, from
    [i * held] on, [(x lxor j) + r]; each run of the loop adds [r]. The buffer 0
    gets this sum and the step's elements, added. *)

val own_trips : int list
(** [own_trips] are trips for the buffer 1 of each of {!loopeds}: none in some
    steps. *)

val no_trips : int list
(** [no_trips] are as many trips, each of them none. *)

val loopeds : (string * Ops.t * (int * (int -> int -> int)) list) list
(** [loopeds] are kernels of 8 steps, each named for what it does on a trip. The
    step [i] starts a register, stores in it on each trip of a loop of as many
    trips as the element [i] of the buffer 1, and then stores what the register
    holds in other buffers, which held 9. The list has the slot of each with a
    function: of [i] and of its trips, what the element [i] then holds. The
    stores of the loop stop reading its count while the kernel is lowered, or
    read it in one place alone, and still run once a trip. *)

val tripless : (string * Ops.t * (int * (int -> int -> int)) list) list
(** [tripless] are kernels as {!loopeds}' for a loop of no trip. Each stores, on
    a trip, an operation of a loaded value by a constant that may decide it,
    [0], [1] or [-1], or a selection of equal arms, or stores at a place that is
    the same for every loaded value, in 32 bits and in 64. *)

val folds : (string * (Ops.t -> Ops.t)) list
(** [folds] are functions of an integer, each named: itself, and some that
    compute from it what is the same for every integer. *)

val sided :
  Dtype.t ->
  rows:int ->
  columns:int ->
  by:Ops.Axis_type.t ->
  gate:(Ops.t -> Ops.t) option ->
  moved:bool ->
  (Ops.t -> Ops.t) ->
  (Ops.t -> Ops.t) ->
  Ops.t
(** [sided dt ~rows ~columns ~by ~gate ~moved first second] is a kernel that
    stores in the buffer 0, of [rows] rows of [columns] elements of [dt], the
    first elements of each, as many as the buffer 4 holds for the row. They are
    [first] of what it computes from those of the buffer 1 where the buffer 3
    holds 3 for the row, and [second] of the same from the buffer 2 elsewhere.
    The rows run by [by]. With [gate] an element is stored only where [gate] of
    the buffer 2's is not 0, and with [moved] its place has an offset that is 0
    whatever the buffer 1 holds. *)

type renewed = {
  trips : int;  (** The trips of a row's loop. *)
  held : bool;  (** The row is in registers over the loop, else in memory. *)
  counted : bool;
      (** The trip is a count that a register holds, else the loop's range. *)
  each : Ops.Axis_type.t;  (** The axis that changes the row's elements. *)
  step : int;  (** The places a trip moves on. *)
  into : int;  (** The first trip's place to store to. *)
  from : int;  (** The first trip's place to load from. *)
}
(** The type for loops that load what the trip stored. *)

val renewed : rows:int -> width:int -> renewed -> Ops.t
(** [renewed ~rows ~width r] is a kernel over [rows] rows of [width] elements,
    in the buffer 1 where [r] is held, and in the buffer 0 where it is not. Each
    trip [t] of a row's loop multiplies every element by 3 and adds 1, and then
    stores its element [t * step + from] in the place [t * step + into]. The
    rows end in the buffer 0. *)

val summed_or_none : kernel
(** [summed_or_none] stores the sum of each row of the buffer 1, or [-1], which
    it computes from the buffer 2, where the buffer 3 holds 3. *)

val holding : threads:int -> held:int -> Ops.t
(** [holding ~threads ~held] is a kernel of one group of [threads] threads. Each
    sums its [held] elements of the buffer 1, from [held] times its index on,
    and stores in the buffer 0 the product of that sum and of each element
    [lxor] the sum: it holds them all at once. The more threads, the fewer
    registers a GPU has for each. *)

val numbering : groups:int list -> threads:int list -> room:int -> Ops.t
(** [numbering ~groups ~threads ~room] is a kernel over a grid of [groups]
    groups along each axis, each of [threads] threads along each. The thread [n]
    of the grid, by its group's indices and then its own, the first the fastest,
    stores [n + 1] in the element [n] of the buffer 0, of [room] elements. In
    that order no two axes can be made one. *)

val or_most : Dtype.t -> int -> kernel
(** [or_most dt n] stores as int32 the first [n - 2] elements of a buffer of
    [n], each read by a gated load, and the greatest [dt] in place of the
    others. *)

val tensor_product :
  ?core:int -> int * int * int -> Dtype.t -> Dtype.t -> kernel
(** [tensor_product ~core (rows, inner, columns) dt dt'] is the product into
    [dt'] of matrices of [dt] of [rows] by [inner] and of [inner] by [columns]:
    on the tensor core of number [core] of the renderer, which is to have these
    types, or by plain loops without [core]. A size that is no multiple of the
    core's is padded to one. *)

val high_halves : Dtype.t * Dtype.t -> kernel
(** [high_halves (from, into)] stores the high halves of 32 integers of [from]
    as integers of [into], half as wide, 16 at a time. *)

val scalars : Ops.t
(** [scalars] selects, divides and converts scalars. *)

val far : Ops.t
(** [far] is a loop of more trips, and an element farther away, than 32 bits
    count. It stores every second element, so that it takes no vectors. *)

val half_around : Ops.t
(** [half_around] stores 2 bytes at an index it loads less [2{^62}]. The bytes
    it subtracts are [2{^63}], half of what an address of 64 bits counts. *)

val runs : (Dtype.t * int) list
(** [runs] is types, each with the numbers of lanes between powers of two. *)

val negative_run : Dtype.t -> int -> Ops.t
(** [negative_run dt n] stores the [n] elements of the buffer 1, negated, in the
    buffer 0, of [n] too, all in one vector. *)

val runs_of_frame : Dtype.t * int -> Ops.t
(** [runs_of_frame (dt, n)] doubles the first [n] elements of a copy of the
    buffer 1 in its frame, and stores their sums with the [n] after them in the
    buffer 0. Each access of the copy is of [n] lanes. *)

val overlaps : Dtype.t list
(** [overlaps] is types of which every machine's vector holds 3 lanes. *)

val run_over_itself : Dtype.t -> Ops.t
(** [run_over_itself dt] copies the 7 elements of the buffer 1 into its frame,
    writes the 3 from each of 0 to 3 in turn over the last 3 of the copy, and
    stores these in the buffer 0. The last two writes read elements that they
    write. *)

val reversed_in_frame : int -> Ops.t
(** [reversed_in_frame n] copies the buffer 1, of [n] float64, into its frame,
    and stores the copy from its last element to its first in the buffer 0, each
    less the last. *)

val gated_read : Dtype.t -> Ops.t
(** [gated_read dt] holds 5 in a register, which each trip of [i] below 6 stores
    in the element [i] of the buffer 0, then replaces by [i + 1]. The register
    is read where [i] is not 3. The trips run in turn. *)

val halves_of_one : Dtype.t -> Ops.t
(** [halves_of_one dt] stores twice the 4 elements of the buffer 1 in a
    register, the register in the buffer 2, and its first two lanes, once from
    what was stored and once from what was read back, in the buffer 0. *)

val table : ?opts:Opt.t list -> string -> Ops.t
(** [table ~opts bytes] is the kernel that copies a constant table of [bytes] to
    the buffer 0, optimized by [opts] (none by default). *)

val calls_an_address : Ops.t
(** [calls_an_address] calls the function at the address that its variable
    [entry] holds ({!Ops.Address}) on the buffer 0, between two stores of one
    vector, which it holds over the call. *)

val calls_programs : Ops.t
(** [calls_programs] is a launch of two calls of one kernel, which instructions
    make calls of its program. *)

val uncallable : (string * Ops.t * string) list
(** [uncallable] is kernels with a call that no instruction set makes, by what
    is wrong with it, and what a set says that it can't do. *)

val all : bytes:int -> int list -> Ops.t list
(** [all ~bytes widths] is {!one} of every computation at each of [widths] and
    on as many lanes as [bytes] hold of its widest source, {!gathers} of every
    pattern, {!kernels}, {!runs_of_frame}, {!run_over_itself},
    {!reversed_in_frame} past the 2047 bytes of riscv64's displacements,
    {!gated_read}, {!halves_of_one}, a {!table}, {!calls_an_address},
    {!calls_programs} and the loops of {!countings}. *)

(** {1:programs Programs} *)

val compile : Renderer.t -> Ops.t -> Ops.t
(** [compile r k] is the program of the kernel [k] by [r]. *)

val listing : Ops.t -> string
(** [listing prg] is the text of the program [prg]. *)

val contains : string -> string -> bool
(** [contains sub s] is [true] iff [sub] is in [s]. *)

val lines : string -> string list
(** [lines s] is the lines of the listing [s], without their margins. *)

val innermost : is_jump:(string -> bool) -> string -> string list list
(** [innermost ~is_jump s] is the lines of each loop of the listing [s] that
    holds no other, from after its label to its jump back. [is_jump] tells a
    mnemonic that jumps to the label it ends with. *)
