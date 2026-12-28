(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The intermediate representation: nodes, patterns and graph rewriting.

    A node ({!t}) is an operation ({!Op.t}) applied to source nodes, with a
    payload ({!type-arg}) and a data type derived from the three. Nodes form a
    directed acyclic graph, and one vocabulary serves every stage of
    compilation: tensor graphs, kernels and programs.

    {b Identity.} Nodes are hash-consed: building a node equal to a live one
    returns that node, so two nodes are structurally equal iff they are
    physically equal ([==]). A node lives as long as something references it.
    Nodes can be built and read from any domain.

    {b Construction.} {!v} builds any node; the constructors below build the
    common ones with the defaults and checks of each operation. Arithmetic
    promotes its operands to a common data type, and has their broadcast shape
    ({!module-type-Elementwise}).

    {b Shapes.} A node's shape is a list of {!type-sint}: integers, or integer
    nodes for sizes known only when the program runs. Comparing such sizes needs
    simplification, so shapes, movements and the functions that read them are
    {!Shape}'s.

    {b Patterns.} {!Upat} describes nodes, {!Pattern_matcher} pairs patterns
    with rules, and {!graph_rewrite} rewrites a graph with them to a fixed
    point.

    {b Errors.} A broken precondition raises [Invalid_argument]. *)

type t
(** The type for nodes. *)

(** {1:axes Axis types} *)

(** Axis types.

    The role of a loop variable ({!Op.Range}) in a kernel. *)
module Axis_type : sig
  (** The type for axis types, in the order ranges nest: a kernel's ranges
      sort by axis type, then identity.

      A thread range a builder writes ({!Global}, {!Local}, {!Warp}) runs its
      points at once: workgroups are independent, and the threads of one meet
      through the barriers the builder orders them by. A store to global
      memory whose index does not read such a range runs in the thread where
      that range is [0]. *)
  type t =
    | Global  (** Across the workgroups of a launch. *)
    | Local  (** Across the threads of a workgroup. *)
    | Warp  (** Across the threads of a warp. *)
    | Weak
        (** A loop not yet assigned to hardware, whose builder promises that
            its trips are independent: of two points of the kernel whose
            values of the range differ, the other ranges free, where one
            writes a cell of global or workgroup memory, the other neither
            reads nor writes that cell, even to write the same value. Its
            trips may then run at once and in any order, as threads, lanes or
            blocks of the host's threads.

            Trips meet only in the {!Op.Reduce} that closes the range, as a
            reduction's range does, or in code the builder makes atomic. A
            trip reads a register cell only after writing it in that trip, or
            one no trip writes: a value carried from trip to trip, as an
            accumulator or a counter, needs a {!Loop}, as does workgroup
            memory used again from trip to trip. A weak range whose bound
            reads memory or another range runs its trips in turn.

            A store that names fewer cells of global or workgroup memory than
            it has points along its weak ranges, each alone or all together,
            where neither its validity nor its gate reads them, breaks the
            promise visibly: its kernel is refused when it is optimised
            ({!Postrange.apply_opts}). Any other broken promise gives
            unspecified results. *)
    | Loop
        (** A loop in order: each trip runs after the one before it, and reads
            what it wrote. *)
    | Upcast  (** Unrolled into vector lanes of a thread. *)
    | Placeholder  (** Stands for an axis while it is built. *)

  val equal : t -> t -> bool
  (** [equal a0 a1] is [true] iff [a0] and [a1] are the same axis type. *)

  val compare : t -> t -> int
  (** [compare] orders axis types by their declaration order in {!t}. *)

  val is_serial : t -> bool
  (** [is_serial a] is [true] iff a range of type [a] is a loop, whose trips one
      thread runs one after another: {!Weak} or {!Loop}. *)

  val letter : t -> string
  (** [letter a] is the letter that names [a] in kernel names: ["g"], ["l"],
      ["w"], ["L"] for {!Weak} and {!Loop}, and ["u"].

      Raises [Invalid_argument] on {!Placeholder}. *)

  val color : t -> Helpers.color
  (** [color a] is the colour [a]'s letter is printed in.

      Raises [Invalid_argument] on {!Placeholder}. *)

  val name : t -> string
  (** [name a] is [a]'s name in upper case, without its [AxisType.] prefix:
      [WEAK]. *)

  val of_string : string -> (t, string) result
  (** [of_string s] is the axis type named [s] ({!name}). The error names [s].
  *)

  val pp : Format.formatter -> t -> unit
  (** [pp] formats an axis type as [AxisType.] followed by its name in upper
      case: [AxisType.WEAK]. *)
end

(** {1:devices Devices} *)

type device = string
(** The type for devices. Devices are named by the caller, such as ["CPU"] or
    ["AMD:1"]; only a disk's name has a meaning here
    ({!Helpers.is_disk_device}). *)

val pp_device : Format.formatter -> device -> unit
(** [pp_device] formats a device as the literal of its name, as {!pp_arg} writes
    a string: ['CPU']. *)

(** {1:sint Symbolic integers} *)

(** The type for symbolic integers: an integer, or an integer node whose value
    is known when the program runs. Functions that return one return [Int]
    whenever the value is known. *)
type sint = Int of int | Sym of t

(** {1:args Arguments} *)

type param_arg = {
  slot : int;
      (** The parameter's position in its function, or [-1] for a named variable
          and for the value a native returns ({!val-native}). *)
  dtype : Dtype.t;  (** The element type. *)
  vmin_vmax : (Dtype.value * Dtype.value) option;
      (** The least and greatest value of a variable, or of what storage that
          states them holds. *)
  name : string option;  (** The name of a variable or a named buffer. *)
  addrspace : Dtype.addr_space;
      (** Where the storage lives; {!Dtype.Alu} for a scalar. *)
  device : device option;  (** The placement of the storage. *)
  volatile : bool;  (** Accesses must not be merged or reordered. *)
  bound : Dtype.value option;  (** The value a variable is bound to. *)
  phase : int;
      (** The bytes by which the storage's first element lies past a multiple
          of [align]: from [0] to [align - 1], a multiple of the element's size
          or of [align], whichever is less, which a copy that changes the
          element type must keep. Vector accesses start only where they are
          aligned to their width. *)
  align : int;
      (** The power of two, from [1] to [16], the width of the widest vector
          access, modulo which the start of the storage is known ([phase]). No
          vector access is wider. *)
}
(** The type for the arguments of {!Op.Param}, {!Op.Refparam}, {!Op.Buffer},
    {!Op.Alloc} and {!Op.Extern}: storage, or a scalar variable. The number of
    elements is the node's first source ({!size_src}). *)

val param_arg :
  ?vmin_vmax:Dtype.value * Dtype.value ->
  ?name:string ->
  ?addrspace:Dtype.addr_space ->
  ?device:device ->
  ?volatile:bool ->
  ?bound:Dtype.value ->
  ?phase:int ->
  ?align:int ->
  slot:int ->
  Dtype.t ->
  param_arg
(** [param_arg ~slot dtype] is the argument with these fields. [addrspace]
    defaults to {!Dtype.Global}; the flags default to [false], [phase] to [0],
    [align] to [16] and the other fields to [None].

    Raises [Invalid_argument] if [align] is not a power of two from [1] to
    [16], or [phase] is not below [align] and a multiple of [dtype]'s size or
    of [align], whichever is less. *)

type estimates = {
  ops : sint;  (** Arithmetic operations. *)
  lds : sint;  (** Bytes loaded and stored. *)
  mem : sint;  (** Bytes of memory touched, each counted once. *)
}
(** The type for the cost estimates of a kernel. *)

val pp_estimates : Format.formatter -> estimates -> unit
(** [pp_estimates] formats [Estimates(ops=0, lds=0, mem=0)]. *)

type split = {
  iterations : sint;  (** The loop's iterations, [0] to [iterations - 1]. *)
  lo : int;  (** The slot of the variable that holds a block's first. *)
  hi : int;  (** The slot of the variable that holds the one after its last. *)
}
(** The type for the loop a host program's launch splits into blocks that the
    host's cores run at once. Its program runs the iterations from the value of
    its variable [lo] up to that of [hi]. *)

type kernel_info = {
  name : string;  (** The kernel's name. *)
  applied_opts : Opt.t list;  (** The optimisations applied, in order. *)
  opts_to_apply : Opt.t list option;
      (** The optimisations to apply, or [None] to choose them. *)
  estimates : estimates option;  (** The kernel's cost. *)
  beam : int;  (** The beam width to search optimisations with, or [0]. *)
  optimized : bool;
      (** Whether the kernel went through the optimiser, which then leaves it
          as it is. *)
  kernel : bool;
      (** Whether the runtime launches it; [false] for a body another kernel
          calls, as a compiled program. *)
  split : split option;  (** The loop its launch splits, if any. *)
  row : bool;
      (** Whether it reduces rows in the kernel that reads them, which the
          optimiser then lays out as a row kernel ({!Heuristic.row}) or refuses.
      *)
}
(** The type for the arguments of a kernel's {!Op.Sink}. *)

val kernel_info :
  ?name:string ->
  ?applied_opts:Opt.t list ->
  ?opts_to_apply:Opt.t list ->
  ?estimates:estimates ->
  ?beam:int ->
  ?optimized:bool ->
  ?kernel:bool ->
  ?split:split ->
  ?row:bool ->
  unit ->
  kernel_info
(** [kernel_info ()] is the argument with these fields. [name] defaults to
    ["test"], the lists to [[]] and [None], [beam] to [0], [optimized] to
    [false], [kernel] to [true], [split] to [None] and [row] to [false]. *)

val function_name : kernel_info -> string
(** [function_name k] is [k.name] as an identifier
    ({!Helpers.to_function_name}). *)

type program_info = {
  global_size : sint list;  (** The number of workgroups on each axis. *)
  local_size : sint list;  (** The threads of a workgroup on each axis. *)
  params : t list;
      (** The parameters, buffers and scalars, one per slot, by slot. Those of a
          launch of programs on a GPU ({!Shape.launch}) are the arguments that
          each program takes, one program's after another's: a slot may repeat.
      *)
  globals : int list;  (** The slots of the buffers. *)
  outs : int list;  (** The slots of the buffers written. *)
  ins : int list;  (** The slots of the buffers read. *)
  target : Helpers.Target.t;  (** The target compiled for. *)
}
(** The type for the arguments of {!Op.Program}. *)

(** What later passes may do to a buffer an {!Op.Stage} makes. *)
type keep =
  | Removable
      (** Drop the axes its value does not vary along, and inline it back
          where that costs little. *)
  | Broadcast
      (** As {!Removable}, for a value its readers would compute again for
          some of its elements: one read where it is broadcast, or a
          gather's source its gathers read at more positions than it holds.
          {!Fusion.fuse} states where it is inlined back. *)
  | Whole
      (** Nothing: a value the user materialises, or a call reads, is stored as
          it is. *)

type stage_opts = {
  device : device option;  (** Where the new buffer lives. *)
  addrspace : Dtype.addr_space;  (** Its address space. *)
  keep : keep;  (** What later passes may do to it. *)
}
(** The type for the arguments of an {!Op.Stage} that makes a buffer. *)

(** The type for code that runs outside the graph. *)
type code =
  | Symbol of string  (** The symbol of an external function. *)
  | Instruction of string
      (** The target's instruction of that name ({!ins}). A function of the same
          name is another code. *)
  | Format of string
      (** Code in the target's language that the call writes: a format string of
          the call's arguments, where [{}] is the next argument, [{i}] the [i]th
          from 0, and [{{] and [}}] are braces, as Python's [str.format] reads
          positional fields; any other field is refused. *)
  | Address
      (** The function of the host at the address that the call's first argument
          holds, called on the others by the host's C convention, which on
          x86-64 is System V's whatever the system, as for kernels. *)

type native = {
  code : code;
  writes : int list option;
      (** The positions, among its call's arguments, of the storage it writes,
          or [None] where they are not known. *)
}
(** The type for the arguments of {!Op.Native}. *)

type call_info = {
  precompile : bool;  (** Compile the body on its own. *)
  inline : bool;
      (** Write the call of code in the target's language into its reader,
          as an expression. *)
  makes : int list;
  frees : int list;
      (** The positions, among the call's arguments, of the storage that the
          call is the first kernel of its schedule to take, and the last, of the
          storage that schedule makes and frees. The schedule sets them and
          reads them alone, to order the call's body, which is inlined in the
          call's place. Its key ({!key}) and its codec keep them, and its
          printed form ({!pp_arg}), as tinygrad's, leaves them out. *)
  write : (int * int) list;
      (** The disjoint writes ({!after_disjoint}) this kernel call is a
          kernel of, each as the write's number in its schedule and the
          position, among the call's arguments, of the state it writes. A
          schedule sets it and reads it alone: a program's key and the call's
          printed form ({!pp_arg}) leave it out. *)
}
(** The type for the arguments of {!Op.Call}. *)

type wmma_axis = (Axis_type.t * int list) * int
(** The type for an axis a tensor core folds: its range's role and identity,
    and its size. *)

type wmma = {
  dims : int * int * int;  (** The matrix dimensions N, M and K. *)
  dtype_in : Dtype.t;  (** The type of the multiplied operands. *)
  threads : int;  (** The threads that cooperate on one product. *)
  upcast_axes : (wmma_axis list * wmma_axis list * wmma_axis list) option;
      (** For each operand, the axes still to fold into it, or [None] once
          folded. *)
}
(** The type for the arguments of {!Op.Wmma}. *)

(** The type for node arguments. Each constructor's doc names the operations
    that carry it. Other operations carry [No_arg], as may {!Op.Sink} and
    {!Op.After}. *)
type arg =
  | No_arg
  | Const of Dtype.const  (** {!Op.Const}: its value. *)
  | Dtype of Dtype.t  (** {!Op.Cast}, {!Op.Bitcast}: the target type. *)
  | Param of param_arg
      (** {!Op.Param}, {!Op.Refparam}, {!Op.Buffer}, {!Op.Alloc}, {!Op.Extern}.
      *)
  | Range of { axis_type : Axis_type.t; axis_id : int list }
      (** {!Op.Range}: its role and identity; {!Op.Noop}: those of the range
          whose branch, or meeting of threads, ends at this place. *)
  | Reduce of { op : Op.t; num_axes : int }
      (** {!Op.Reduce}: the operation, and how many leading axes it reduces ([0]
          for a kernel's reduction over range sources). *)
  | Device of device  (** {!Op.Copy}: the target. *)
  | String of string
      (** {!Op.Special}, {!Op.Linear}: a name; {!Op.Source}: the source text;
          {!Op.Load}, {!Op.Store}: a flag of the access. *)
  | Bytes of string  (** {!Op.Binary}: the bytes. *)
  | Stage of stage_opts  (** {!Op.Stage}. *)
  | Kernel of kernel_info  (** {!Op.Sink}: the root of a kernel. *)
  | Program of program_info  (** {!Op.Program}. *)
  | Native of native  (** {!Op.Native}. *)
  | Call of call_info  (** {!Op.Call}. *)
  | Wmma of wmma  (** {!Op.Wmma}. *)
  | Disjoint  (** An {!Op.After} of disjoint stores ({!after_disjoint}). *)

val equal_arg : arg -> arg -> bool
(** [equal_arg a0 a1] is structural equality, with constants compared by
    {!Dtype.equal_const} and nodes by [==]. *)

val pp_arg : Format.formatter -> arg -> unit
(** [pp_arg] formats an argument as the literal that denotes it: [None], [42],
    [ConstFloat(1.5)], [True], [Invalid], [dtypes.f32], [(AxisType.WEAK, 0)],
    [(Ops.ADD, 0)], ['CPU'], [b'ab\x00']. A string or bytes is in single quotes,
    or in double quotes where it holds a single quote and no double one. A
    backslash and that quote take a backslash before them, a newline, tab and
    carriage return are written [n], [t] and [r] after one, and another control
    character, and in bytes a byte past [0x7f], is written [x] and two
    hexadecimal digits after one.

    The records print as calls:
    - {!Param}: the slot and the type, then the fields that differ from their
      defaults, by name, a float a variable is bound to as a constant:
      [ParamArg(-1, dtypes.weakint, vmin_vmax=(1, 10), name='i', ...)],
      [val=ConstFloat(1.5)];
    - {!Kernel}: [KernelInfo(name='test', applied_opts=(), opts_to_apply=None,
      estimates=None, beam=0)];
    - {!Program}: [ProgramInfo(global_size=(1, 1, 1), local_size=(1, 1, 1),
      params=(), ...)];
    - {!Stage}:
      [StageOpts(device='CPU', addrspace=AddrSpace.GLOBAL, removable=True,
       broadcast=False)], [removable] [False] for {!Whole} only and [broadcast]
      [True] for {!Broadcast} only;
    - {!Native}: [NativeInfo(code='f', fmt=False)], [fmt] [True] for {!Format}
      and [code] [None] for {!Address}, whatever it writes, and an
      {!Instruction} as a {!Symbol} of its name;
    - {!Call}: [CallInfo(None, True, False, False, None)], [precompile] and
      [inline] second and fourth.

    Raises [Invalid_argument] on an integer that {!Bigint.to_string} refuses. *)

(** {1:nodes Nodes} *)

val v : ?src:t list -> ?arg:arg -> Op.t -> t
(** [v ~src ~arg op] is the node [op] of [src] (default [[]]) with argument
    [arg] (default [No_arg]).

    Its data type is derived from [op], [src] and [arg] ({!dtype_of}). The
    operations whose type comes from their argument need its shape: {!Op.Const}
    a [Const], {!Op.Cast} and {!Op.Bitcast} a [Dtype], and {!Op.Param},
    {!Op.Refparam}, {!Op.Buffer}, {!Op.Alloc} and {!Op.Extern} a [Param].

    An integer literal among [src] holds its value at the integer type the
    operation fixes for it, wrapped to that type's width, so every rule and fold
    reads the machine value of a literal without knowing to wrap it: a
    comparison at its operands' {!Dtype.least_upper}, another binary or ternary
    operation at its own type, a cast at its target. On a {!Dtype.Uint8}, [300]
    is [44] and [-1] is [255]. The node stays a bare weak literal. A
    shift's count and a power's exponent ({!is_number}) are numbers and keep
    their value. A float type leaves a literal alone.

    Raises [Invalid_argument] if no type can be derived, as for a {!Op.Where}
    whose condition is not boolean.

    An exception raised asynchronously inside [v], as [Sys.Break] on Ctrl-C or
    a test runner's timeout is, passes through it: later calls on any domain
    find each node built before. *)

val op : t -> Op.t
(** [op u] is [u]'s operation. *)

val is : Op.t -> t -> bool
(** [is o u] is [true] iff [u]'s operation is [o]. *)

val is_movement : t -> bool
(** [is_movement u] is [true] iff [u]'s operation is in {!Op.Set.movement}. *)

val is_elementwise : t -> bool
(** [is_elementwise u] is [true] iff [u]'s operation is in
    {!Op.Set.elementwise}. *)

val dtype : t -> Dtype.t
(** [dtype u] is [u]'s data type. *)

val src : t -> t list
(** [src u] is [u]'s sources, in order. *)

val nth : t -> int -> t
(** [nth u i] is the [i]th source of [u], from [0].

    Raises [Invalid_argument] if [u] has no [i]th source. *)

val arg : t -> arg
(** [arg u] is [u]'s argument. *)

val replace : ?op:Op.t -> ?src:t list -> ?arg:arg -> t -> t
(** [replace u] is [u] with the given fields replaced; [u] itself if none
    changes. *)

val with_first : t -> t -> t
(** [with_first u x] is [u] with [x] in place of its first source.

    Raises [Invalid_argument] if [u] has no source. *)

val equal : t -> t -> bool
(** [equal u0 u1] is [u0 == u1]: structural equality, since nodes are
    hash-consed. *)

val compare : t -> t -> int
(** [compare] is a total order compatible with {!equal}. It depends on the order
    in which nodes were built; see {!compare_structure} for one that does not.
*)

val hash : t -> int
(** [hash u] is a hash of [u], compatible with {!equal}. *)

val pp : Format.formatter -> t -> unit
(** [pp] formats a node and its sources, one per line and indented, as the calls
    that build them:
    {v
    UOp(Ops.ADD, arg=None, src=(
      x0:=UOp(Ops.CONST, arg=42, src=()),
      x0,))
    v}
    A node reached more than once is named [xN:=] where first printed and [xN]
    afterwards. The argument prints as {!pp_arg}, and raises as it does. *)

val compare_structure : t -> t -> int
(** [compare_structure u0 u1] orders by operation, then argument as {!pp_arg}
    prints it, then data type, then sources, recursively. The order does not
    depend on how or when the nodes were built.

    Raises as {!pp_arg} does where it prints an argument. *)

val structure_ranks : t -> t array -> int array
(** [structure_ranks u nodes] numbers each of [nodes], which [u] reaches, call
    bodies included, in the order of {!compare_structure}: of two of them [n0]
    and [n1], [n0]'s number is less than [n1]'s exactly when
    [compare_structure n0 n1 < 0], and the two are equal exactly when it is [0].
    It costs about the nodes [u] reaches times their logarithm, where
    {!compare_structure} walks the graphs it compares.

    Raises [Invalid_argument] if [u] does not reach one of [nodes], and as
    {!pp_arg} does where it prints an argument. *)

val key : t -> string
(** [key u] is a digest of [u]'s operation, type, argument and sources,
    recursively, a node an argument holds entering by its own key: equal for
    equal graphs, whenever and wherever they are built, and different for
    different ones, but for the marks of a call's writes ([call_info]'s
    [write]), which it leaves out. Other nodes that {!pp} prints alike, as NaNs
    of different bits are, key apart.

    Raises as {!pp_arg} does on an argument of [u]. *)

val key_with : arg:(t -> arg option) -> t -> string
(** [key_with ~arg u] is the {!key} of the graph [u] would be with each node
    [n] for which [arg n] is [Some a] taking the argument [a], computed without
    building that graph. Each such [a] must be an argument [n]'s operation
    takes and keep [n]'s data type, as a storage parameter's slot does: the
    key is not that of a graph whose types it would change. [arg] is called
    once on each node of [u].

    Raises as {!key} does. *)

(** Hash tables keyed by nodes. *)
module Tbl : sig
  include Hashtbl.S with type key = t

  val listed : 'a list t -> key -> 'a list
  (** [listed tbl u] is the list that [tbl] binds to [u], or [[]] if it binds
      none. *)

  val push : 'a list t -> key -> 'a -> unit
  (** [push tbl u x] binds [u] to [x :: listed tbl u] in [tbl], in place of its
      list. *)
end

(** Sets of nodes that remember the order in which nodes joined them. *)
module Nodes : sig
  type node := t

  type t
  (** The type for sets of nodes. *)

  val mem : node -> t -> bool
  (** [mem u s] is [true] iff [u] is in [s]. *)

  val of_list : node list -> t
  (** [of_list us] is the set of the distinct nodes [us], which join it in
      order. *)

  val to_list : t -> node list
  (** [to_list s] is the nodes of [s] in the order they joined it. *)

  val fold : (node -> 'a -> 'a) -> t -> 'a -> 'a
  (** [fold f s acc] folds [f] over the nodes of [s] in the order they joined
      it. *)

  val cardinal : t -> int
  (** [cardinal s] is the number of nodes of [s]. *)
end

(** {1:types Data types} *)

val dtype_of : Op.t -> t list -> arg -> Dtype.t
(** [dtype_of op src arg] is the data type of the node [op] of [src] with
    argument [arg]. Unary operations and movements keep their source's type,
    comparisons are {!Dtype.t.Bool}, transcendentals widen to a float,
    broadcastable operations promote ({!promo_dtype}), and effects are
    {!Dtype.Void}. A transcendental of {!invalid} keeps its type,
    {!Dtype.t.Bool}. [`Invalid] marks a lane that is never read ({!get_valid}),
    so it has no value to widen.

    Raises [Invalid_argument] if there is none. *)

val promo_dtype : t list -> Dtype.t
(** [promo_dtype us] is the common type of [us]: theirs if they share it, their
    least upper bound ({!Dtype.least_upper}) otherwise. *)

val identity_element : Op.t -> Dtype.t -> Dtype.const
(** [identity_element op dt] is the value [e] of type [dt] with [op e x = x] and
    [op x e = x] for every [x] of type [Dtype.strong dt] ({!Dtype.strong}), or
    of {!Dtype.Int64} for a weak integer: [0] for {!Op.Add}, [1] for {!Op.Mul},
    and that type's least value for {!Op.Max}. The exceptions are [x = -0.]
    under {!Op.Add}, since [0. + -0.] is [0.], and a NaN [x] under {!Op.Max},
    whose maximum with [e] is [e] or the NaN by the order of the operands
    ({!exec_alu}).

    Raises [Invalid_argument] for any other [op]. *)

(** {1:graphs Graphs}

    A walk of a graph, by {!toposort}, {!topovisit}, {!graph_rewrite} or a
    function built on them, that an exception ends, one raised asynchronously
    as [Sys.Break] is included, leaves later walks on any domain their
    results. *)

(** The type for how a walk of a graph treats a call ({!Op.Call}), whose first
    source is its body. *)
type calls =
  | Enter  (** A call's body is walked with its arguments. *)
  | Skip  (** A call's body is left out: the call is its arguments alone. *)

val toposort : ?gate:(t -> bool) -> calls:calls -> t -> t list
(** [toposort ~gate ~calls u] is [u] and the nodes it reaches, each after its
    sources, in the order a depth-first walk of the sources, in order, finishes
    them. The walk enters only the nodes [gate] accepts (default all), and
    treats calls as [calls] says. *)

val to_array : t list -> t array
(** [to_array us] is [Array.of_list us], which it fills as {!Helpers.init_array}
    does. *)

val topovisit : t -> (t -> 'a) -> 'a Tbl.t -> 'a
(** [topovisit u f cache] is [f u], after [f] has been applied to each node [u]
    reaches, each after its sources, and stored in [cache]. A node already in
    [cache] is not visited again, and the walk does not pass through it to its
    sources. *)

val backward_slice : calls:calls -> t -> Nodes.t
(** [backward_slice ~calls u] is the nodes [u] reaches, without [u], in
    {!toposort}[ ~calls]'s order. *)

val backward_slice_with_self : calls:calls -> t -> Nodes.t
(** [backward_slice_with_self ~calls u] is [u] followed by
    [backward_slice ~calls u]. *)

val op_in_backward_slice_with_self : calls:calls -> t -> Op.t list -> bool
(** [op_in_backward_slice_with_self ~calls u ops] is [true] iff [u] or a node of
    [backward_slice ~calls u] has an operation in [ops]. *)

val reaches_access : t -> bool
(** [reaches_access u] is [true] iff [u] is or reaches, calls aside, an
    {!Op.Index} or an {!Op.Load}: whenever it computes from memory, and also
    where its only index selects a lane of a computed vector. Memory needs both
    nodes: until loads are explicit an element is read by its index alone, and a
    load of several elements is addressed by an {!Op.Shrink} of its storage, or
    a register's by the register, with no index. *)

val reaches : ?gate:(t -> bool) -> calls:calls -> t -> t -> bool
(** [reaches ~gate ~calls u x] is [true] iff [x] is [u] or a node [u] reaches,
    treating calls as [calls] says, through nodes other than [x] that [gate]
    accepts (default all). *)

val split_uop : t -> Op.t -> t list
(** [split_uop u op] is the operands of the tree of [op] nodes rooted at [u],
    left to right: [[u]] if [u]'s operation is not [op]. Where [op] is in
    {!Op.Set.idempotent}, each operand is given once, at its first place, in
    time linear in the nodes the tree shares. *)

(** {1:shapes Shapes} *)

val broadcast_shape : sint list list -> sint list
(** [broadcast_shape shapes] is the shape [shapes] broadcast to: aligned to the
    right, each axis is the size of its sources that is not [1], or [1] if all
    are. Of no shape it is [[]], which broadcasts with every shape to that
    shape.

    Raises [Invalid_argument] if an axis has two different sizes other than [1].
*)

val to_max_shape : sint list -> int list
(** [to_max_shape s] is [s] with each symbolic size replaced by its greatest
    value. *)

val sint_to_uop : ?dtype:Dtype.t -> sint -> t
(** [sint_to_uop ~dtype s] is [s] as a node of type [dtype], by default
    {!Dtype.Weak_int}. *)

(** {1:ranges Ranges} *)

val range_start : Op.t -> int option
(** [range_start op] is the index of the first source of an [op] node that is a
    range it ends: [1] for {!Op.Stage}, {!Op.Reduce} and {!Op.End}, [0] for
    {!Op.Linear}, and [None] otherwise: a call ends none of the ranges its
    arguments run inside. *)

val ended_ranges : t -> t list
(** [ended_ranges u] is the ranges that [u] closes: those among its range
    sources, those a {!Op.Barrier} or an {!Op.After}'s effects close, the loop a
    {!Op.Backedge} repeats, and those that the places a {!Op.Stage} stores at
    are computed from, but for a range that only a bound, a divisor or an order
    reads. *)

val ranges : t -> Nodes.t
(** [ranges u] is the ranges [u] runs inside: [u] itself if it is a range, then
    those its sources run inside, minus those it closes. *)

val axis_id : t -> int list
(** [axis_id r] is the identity of the range [r].

    Raises [Invalid_argument] if [r] is not a range. *)

val axis_type : t -> Axis_type.t
(** [axis_type r] is the role of the range [r].

    Raises [Invalid_argument] if [r] is not a range. *)

val reduce_arg : t -> Op.t * int
(** [reduce_arg r] is the operation the reduce [r] combines by, and how many
    leading axes of its source it reduces in place.

    Raises [Invalid_argument] if [r] is not an {!Op.Reduce}. *)

val is_loop_range : t -> bool
(** [is_loop_range u] is [true] iff [u] is an {!Op.Range} of axis type
    {!Axis_type.Loop}. *)

val bound_loads : t -> bool
(** [bound_loads r] is [true] iff the range [r] has a bound that, its ordering
    after effects ({!Op.After}) aside, reads memory, as [j < x[i]]: how many
    trips the loop runs is what memory holds. A bound reads memory through a
    load ({!Op.Load}) or through an index ({!Op.Index}) into global or workgroup
    storage ({!Dtype.Global}, {!Dtype.Local}), as a scheduled kernel reads it
    before its loads are explicit.

    Raises [Invalid_argument] if [r] is not a range. *)

val known_at_launch : t -> bool
(** [known_at_launch r] is [true] iff the range [r] has a bound that, its
    ordering after effects ({!Op.After}) aside, reads no range and no memory
    ({!bound_loads}), as [j < n] for a variable [n] and unlike [j < x[i]] or
    [j < i + 1]: a launch computes it from the run's variables alone, before the
    kernel runs, as it does a count of workgroups or of blocks.

    Raises [Invalid_argument] if [r] is not a range. *)

val compare_range_arg : t -> t -> int
(** [compare_range_arg r0 r1] orders the ranges [r0] and [r1] by argument: axis
    type ({!Axis_type.compare}), then identity, lexicographically, a prefix
    before its extensions.

    Raises [Invalid_argument] if [r0] or [r1] is not a range. *)

val closed_ranges : t -> t list
(** [closed_ranges e] is the ranges that [e], an {!Op.End} or a reduce, closes,
    each once, the greatest by argument first ({!compare_range_arg}), which is
    the innermost. A source that runs in no range closes none, as the constant
    that a range of one trip is, and the index of a hardware thread.

    Raises [Invalid_argument] if [e] lists a value computed from a range in the
    place of the range: who replaces a range says which run instead ({!rerun}).
*)

val range_str : ?color:bool -> t -> string
(** [range_str ~color r] is [r]'s identity written with underscores, a negative
    part written [m] and its magnitude: [0_1], [m1]. It is in [r]'s axis colour
    if [color] (default [false]). *)

val multirange_str : ?color:bool -> ?pad:int -> t list -> string
(** [multirange_str ~color ~pad rs] is the {!range_str} of each of [rs], sorted
    by argument, separated by commas and padded with spaces to [pad] printed
    columns. *)

(** {1:eval Evaluating} *)

val vmin : t -> Dtype.value
(** [vmin u] is a lower bound of every value [u] can take. *)

val vmax : t -> Dtype.value
(** [vmax u] is an upper bound of every value [u] can take. A node that takes no
    value, such as a range or hardware index whose end is [0], may have [vmin u]
    above [vmax u].

    Bounds follow interval arithmetic through the integer operations, the
    less-than and equality comparisons, selections, casts, bitcasts between
    integers of one size, and the sums and maxima of weak integers over ranges,
    a sum's holding each of its partial results. A constant table has those of
    its values, storage those it states, and a load those of what it reads; a
    pad, and a read at a masked coordinate, take in [0]; elsewhere they are the
    bounds of [u]'s type. A constant is its own bounds, but a NaN, which no
    bounds hold, and [`Invalid], which has no value, have their type's. A
    stack's bounds span its elements'. A number reads a boolean as [0] or [1],
    so a numeric stack or selection with an [`Invalid] element, a boolean, spans
    [0] and [1] too. A committed integer wraps at its width, and so does a weak
    integer operand of an operation on one ({!operand_bounds}): an interval that
    leaves its type moves into it whole where its two ends wrap by the same
    multiple of 2{^ width}, and is the type's bounds elsewhere. A table holding
    a NaN has its type's bounds. A selection by an integer comparison [a < b]
    bounds a branch that is [a]'s value plus a constant, neither sum wrapping,
    on that branch's side of [b]: [where (x < 3) x (x - 3)] over [x] in [[0, 5]]
    is in [[0, 2]]. A comparison of floats is never bounded to [true]: a NaN
    compares false.

    A sum, difference or product of committed floats with finite bounds has
    bounds that hold every rounded result and lie within the exact interval of
    its operands' bounds widened by a relative 2{^ -m} and its type's least
    normal, [m] its mantissa bits, a target that flushes subnormals to zero
    included; one that may overflow its type has its type's bounds. A float
    truncation and negation map their operand's bounds, and a selection by
    [a < b] bounds the branch it picks to where that holds. Finite float bounds
    state that a value is not NaN, so a float nothing bounds has infinite
    bounds, in a type without infinities too. *)

val running_bounds : ?lanes:int -> t -> Dtype.value * Dtype.value
(** [running_bounds ~lanes r] is the bounds of the sum or the maximum [r]
    ({!Op.Reduce}) of integers, each term of [lanes] of them (default [1]): a
    sum's hold each of its partial results, computed without wrapping. They are
    those of [r]'s type for a product and a maximum that may have no term. *)

val operand_bounds : t -> t -> Dtype.value * Dtype.value
(** [operand_bounds u s] is the bounds of [u]'s source [s] as [u] reads it: an
    operation on a committed integer commits a weak integer operand to its type,
    which wraps it, and its bounds with it, as {!vmin} states; an operation on a
    committed float commits a weak float operand to its type, which rounds it,
    and its bounds round with it. A shift's count is a number of bits and keeps
    its own bounds. *)

val overflows : t -> Dtype.t -> bool
(** [overflows u dt] is [true] iff [u]'s bounds reach outside [dt]'s. *)

val uncast_int : t -> t option
(** [uncast_int u] is the integer [x] that [u] casts to an integer type that
    holds [x]'s bounds, so that [u] has [x]'s value. It is [None] of another
    node. *)

val fits_no_int : t -> bool
(** [fits_no_int u] is [true] iff [u]'s bounds are known and neither
    {!Dtype.Int64} nor {!Dtype.Uint64} holds them: no machine integer can carry
    every value of [u]. Bounds at a weak integer's own range, as of a node
    nothing bounds, are not known. *)

val exact : Dtype.t -> Dtype.value list -> bool
(** [exact dt vs] is [true] iff [dt] is not a committed integer type, or each of
    [vs] is one of its values. Arithmetic on a committed integer type wraps at
    its width, so it computes what unbounded integers do only where every value
    it takes, [vs], is [exact]. *)

val exec_alu :
  ?truncate_output:bool -> Op.t -> Dtype.t -> Dtype.const list -> Dtype.const
(** [exec_alu ~truncate_output op dt args] computes the arithmetic operation
    [op] on the scalars [args], one lane of a vector operation, exactly, then
    truncates the result to [dt] ({!Dtype.truncate}) if [truncate_output]
    (default [true]). Integers are unbounded before truncation, and an integer
    to a negative integer power truncates toward [0]: it is [0] but for [1] and
    [-1]. A shift's count and a power's exponent are numbers, read at no width:
    truncated to a committed integer type a left shift by a count of its width
    or more is [0], a right shift is the floor of its division by 2{^ count},
    whatever the count, and a power is computed in the type's bits, whatever the
    exponent. Out-of-domain values follow IEEE: [log2 0.] is [-inf], [sqrt] of a
    negative is NaN, [1. /. 0.] is an infinity of the operand's sign, [sin] of
    an infinity is NaN, and an overflowing [exp2] or [pow] is the infinity IEEE
    gives. A float [log2], [exp2] and [pow] are correctly rounded to a double,
    ties to even, and [sin] is but where rounding it needs more than 192 bits
    past its argument's reduction; each is the same on every host, as is a float
    {!Op.Mulacc}, the exact [x * y + z] rounded once, to [dt] if truncated and
    to a double otherwise. The NaN of an operation none of whose operands is NaN
    is {!Dtype.nan}, whatever the host gives. {!Op.Fdiv} is IEEE division: a
    zero divisor gives an infinity of the quotient's sign, and [0. /. 0.] is
    NaN. {!Op.Trunc} of a float is IEEE's, a float of its operand's sign: [trunc
    (-0.5)] is [-0.]. {!Op.Max} is [y] if [x < y] and [x] otherwise, as compiled
    code computes it, so a NaN wins only as the first operand. A binary
    operation on [`Invalid] is [`Invalid]. {!Op.Where} is the branch it picks,
    [`Invalid] included; its condition must not be [`Invalid]. {!Op.Where} and
    {!Op.Neg} convert nothing: truncated, a float NaN they give is
    {!Dtype.val-const} of [dt], which keeps the operand's sign, flipped by
    {!Op.Neg}, and its payload, a signalling NaN staying one, in a float of 16
    bits or more. An integer division or remainder of floats, which no checked
    graph holds ({!Spec}), has an unspecified value.

    Raises [Invalid_argument] if [op] is not an arithmetic operation or is
    {!Op.Threefry}, which it does not compute, if [args] are not as many as
    [op]'s operands, for a shift by a negative count, which has no value, for a
    left shift of a non-zero integer by more than {!max_exact_shift} bits that
    nothing truncates, and for a power that nothing truncates and {!exact_power}
    leaves out. Nothing truncates at a weak [dt], or without [truncate_output].
*)

val is_number : t -> int -> bool
(** [is_number u i] is [true] iff source [i] of [u] is a number and no value of
    its peer's type, so that it never wraps at that type's width: the count of a
    {!Op.Shl} or {!Op.Shr}, or the weak integer exponent of an {!Op.Pow} of an
    integer base. *)

val exact_power : Dtype.value -> Dtype.value -> bool
(** [exact_power b e] is [true] iff [b ** e], for integers [b] and [e], can be
    computed exactly in {!exec_alu} when nothing truncates: a base of [0], [1]
    or [-1], a negative [e], or [e] times the bits of [|b|] at most
    {!max_exact_shift}, a bound of the power's bits that needs no power
    computed. *)

val max_exact_shift : int
(** [max_exact_shift] is the most bits a left shift that nothing truncates
    computes exactly in {!exec_alu}. Past every committed integer's width, it
    bounds what one constant in a program may make the compiler allocate. *)

(** {1:syntax Construction} *)

val const : ?dtype:Dtype.t -> Dtype.const -> t
(** [const ~dtype c] is the constant [c] of type [dtype]. Without [dtype], or
    for [`Invalid], it is the weak literal of [c]'s kind ({!Dtype.of_const}). A
    constant of any other type is a {!Op.Cast} of the literal, whose value is
    [c] converted to [dtype] ({!Dtype.val-const}). *)

val int : ?dtype:Dtype.t -> int -> t
(** [int ~dtype n] is [const ~dtype (`Int n)]. *)

val float : ?dtype:Dtype.t -> float -> t
(** [float ~dtype x] is [const ~dtype (`Float x)]. *)

val bool : ?dtype:Dtype.t -> bool -> t
(** [bool ~dtype b] is [const ~dtype (`Bool b)]. *)

val invalid : t
(** [invalid] is [const `Invalid]. *)

val value : t -> Dtype.const
(** [value c] is the value of the constant [c], read through a cast.

    Raises [Invalid_argument] if [c] is neither a constant nor a cast of one. *)

val is_literal : t -> bool
(** [is_literal u] is [true] iff [u] is a constant or a cast of one, whose value
    {!value} reads. A constant of a type other than the weak ones is a cast of
    one: [int ~dtype:Int32 16] is a cast of the weak [16]. *)

val is_invalid : t -> bool
(** [is_invalid u] is [true] iff [u] is the constant [`Invalid]. *)

val ccast : t -> Dtype.t -> t
(** [ccast u dt] is [u] as a [dt] constant if [u] is a constant, and [cast u dt]
    otherwise. *)

val cconst : Dtype.t -> Dtype.const -> t
(** [cconst dt c] is the cast to [dt] of the literal [c], even where {!const}
    would fold the cast away. *)

val sink : ?kernel:kernel_info -> t list -> t
(** [sink ~kernel us] is the {!Op.Sink} of [us], the root of the kernel [kernel]
    if given. Outside a kernel, [us] are what a graph computes; their order
    orders no effect ({!after}). *)

val group : t list -> t
(** [group us] is the empty {!Op.Stack} ordered after [us] ({!after}): the
    effects [us] merged without a value. [group [u]] is [u]. *)

val is_group : t -> bool
(** [is_group u] is [true] if and only if [u] is an {!Op.After} of the empty
    {!Op.Stack}, as {!group} makes of several effects. *)

val broadcast : t -> int -> t
(** [broadcast u n] is the {!Op.Stack} of [n] copies of [u], or [u] if [n] is
    [1]. *)

val index : t -> t list -> t
(** [index u idxs] is the {!Op.Index} of [u] by [idxs]; the [i]th source of a
    stack if [u] is a stack of [n] sources and [idxs] the weak integer literal
    [i], a negative [i] counting from the end ([-1] the last).

    Raises [Invalid_argument] if [i] is outside [-n] to [n - 1]. *)

val load : t -> t list -> t
(** [load p rest] is the {!Op.Load} through [p]. *)

val store : ?gate:t -> t -> t -> t
(** [store p x] is the {!Op.Store} of [x] through [p], guarded by [gate], with
    [x] as it is; {!Shape.store} first broadcasts [x] to [p]'s shape. A tensor
    graph that stores through a broadcast is refused when it is prepared
    ({!Prepare.prepare_rangeify}). A store through a pad or a selection writes
    the elements that lie in storage, or is refused when its kernel is compiled,
    as one wholly in padding is. A tensor graph's store with a [gate] is refused
    there too. The positions of an index in [p] must not be [`Invalid]: a view
    of one element may drop them, and that element is then written. Outside a
    kernel, {!after} says which state of its storage a store is over. A store
    through a bitcast to a type of another size writes the bytes it views.
    Unless that bitcast is the outermost and the only one that resizes, they are
    one run of the storage's bytes, which begins and ends on whole elements of
    the storage where a bound variable places either end, or the store is
    refused when it is prepared ({!Prepare.prepare_rangeify}). *)

val end_ : t -> t list -> t
(** [end_ u rs] is the {!Op.End} of the ranges [rs] around [u], or [u] if [rs]
    is empty.

    Around a call, outside a kernel, it is a loop: [rs] are {!Axis_type.Loop}
    ranges, and the call runs whole once for each value of them, the first
    varying slowest, whether or not it is compiled on its own. An end of such an
    end is one loop over the outer end's ranges and the inner's, the outer's
    varying slowest. A loop runs one call: outside a kernel, an end of a call
    over a range of another type, an end of a {!group}, of calls or of stores,
    or an end around calls or loops in any other form ({!backedge},
    {!Op.Linear}), is refused when the graph is scheduled ({!Prepare.sequence}).
    Several calls or stores, or a loop, run in a loop as the call of a body that
    runs them.

    Around a {!backedge} of a call, over one {!Axis_type.Weak} range [l] of
    lanes, the points of [l], one thread each, not the lanes of a vector, or the
    [0] that a range of one lane simplifies to, it is a loop of lanes: one
    kernel over the lanes, the call's body inlined, and every tensor call it
    reaches, in which each lane runs its trips as the back edge alone would over
    that lane's arguments, apart from the other lanes and in no order with them.
    Each argument the call writes is a carry: its view moves with [l], and the
    lanes' elements do not overlap; no other argument names storage a carry
    writes but the carry's own view, read as the carry, no two written arguments
    view one row, and the call writes no storage it is not passed; the back
    edge's condition is a carry of one boolean at each lane. The call's
    parameters name the carries as a trip starts, and each of its effects reads
    the states its body names ({!after}); the carries take their last states
    once the trip is done. The carries, the call's own storage, one for each
    lane and each trip, and the copies a trip makes of them lie in each lane's
    registers while they fit a thread's private memory
    ({!Renderer.t.private_max}), and past it in rows of new storage. A loop of
    lanes otherwise formed, or whose call reaches code or a loop, is refused
    when the graph is scheduled ({!Prepare.sequence}); one whose registers, with
    a stage of a trip's values that cannot move to storage, pass a thread's
    private memory, when its kernel is compiled ({!Stage.check_frame}). *)

val backedge : t -> loop:t -> cond:t -> t
(** In a kernel, [backedge u ~loop ~cond] runs [u], then repeats [loop] while
    [cond] holds.

    Around a call outside a kernel, or around an {!Op.Linear} of calls in a
    schedule ({!Schedule.create_schedule}), it tests [cond] before each trip:
    [loop] is a {!Axis_type.Loop} range, or the [0] that a range of one trip
    simplifies to, [cond] is storage of one boolean, and the calls run in order
    once per trip of [loop] while [cond] holds, so they may run no trip, each
    whole, whether or not it is compiled on its own. Outside a kernel, a back
    edge around anything but a call is refused when the graph is scheduled
    ({!Prepare.sequence}), as {!end_} says. Under an {!end_} over lanes,
    [cond] is one element of storage at each lane, and the back edge is each
    lane's loop ({!end_}): its condition is tested as the lane starts and after
    each trip, with the trip count below [loop]'s bound; any other [cond] that
    moves with ranges is refused. *)

val after : t -> t list -> t
(** [after u deps] is [u] ordered after [deps], or [u] if [deps] is empty.

    Outside a kernel, a graph's stores, calls and loops of calls are its
    effects, each run once. An {!Op.After} of storage whose [deps] list effects
    names a state of it: the latest of the state [u] names, the states its
    effects leave the storage in, and the states of the storage its effects read
    or run after. The effects land in the order listed, the first over the state
    [u] names, or over a later one it reads or runs after, each reading the
    states the graph names, older states as they were, so a later store wins
    where stores overlap. An effect runs after the state of each {!Op.After}
    that lists it and whose storage it writes, after the effects listed before
    its first place there, and after the effects whose states it reads; nothing
    else orders effects, neither the order of a {!sink}'s items nor where a walk
    of the graph first meets an effect. An effect listed again over a state that
    already holds it adds no order: it lands at its first place. A destination,
    and an argument a call writes, writes the storage as the effect runs; the
    state it names decides which state an unlisted write is over, below.

    Each state has at most one successor. A write is over the state of the
    {!Op.After} of its storage that lists it; a write no {!Op.After} of its
    storage lists is over the state its destination names. Two writes over one
    state (an {!Op.After} over a view of a state is a write over that state)
    leave undecided which lands last, unless one runs after the other, reading a
    state the other made or a value ordered after it: such writes are refused
    when the graph is scheduled ({!Schedule.create_linear}). List them
    in one {!Op.After}, in the order they land, or one over the {!Op.After} of
    the other; stores of disjoint elements, in one {!after_disjoint}. An effect
    listed over a state that needs it, which would then run before itself, is
    refused too.

    One whose [deps] are all {!Op.After}s, or whose [u] is no storage nor a
    state of it, names no state of its own: it holds [u]'s value, and an effect
    that reads it runs after the effects [deps] reach, which run whether read or
    not. One whose [deps] are all {!Op.After}s is a join ({!is_join}). *)

val after_disjoint : t -> t list -> t
(** [after_disjoint u stores] is {!after} [u stores] with a promise from its
    maker: [stores], the stores of one write of [u]'s storage, write pairwise
    disjoint elements, none reads an element another writes, and every kernel of
    them may run at once. A schedule then runs the kernels of this write as one
    launch, where it can, without testing which elements each writes
    ({!Schedule.create_linear}).

    Stores that break the promise give undefined values: a {!after} of them,
    unmarked, runs them in the order listed. Elements are the storage's: two
    stores into bytes of one element through a narrower type ({!store}) each
    write that element whole. *)

val is_disjoint : t -> bool
(** [is_disjoint u] is [true] iff [u] is the {!Op.After} of an
    {!after_disjoint}. *)

val is_join : t -> bool
(** [is_join u] is [true] iff [u] is an {!Op.After} whose dependencies are all
    {!Op.After}s: a join, which holds the value of its first source, read after
    them, and writes nothing ({!after}). *)

val without_after : t -> t
(** [without_after u] is [u] without its {!Op.After}s. *)

val with_deps : t -> t * t list
(** [with_deps u] is {!without_after}[ u] and all that its {!Op.After}s order it
    after. *)

val at_storage : (t -> t) -> t -> t
(** [at_storage f at] is [at] with its storage [s] replaced by [f s]: the first
    source of the {!Op.Index} or {!Op.Shrink} that [at] is under its casts, or
    what they cast where it is neither. *)

val barrier : t list -> t
(** [barrier deps] is the {!Op.Barrier} of [deps]. *)

val range : ?axis_type:Axis_type.t -> ?dtype:Dtype.t -> sint -> int list -> t
(** [range ~axis_type ~dtype end_ axis_id] is the loop variable counting from
    [0] to [end_], excluded, of type [dtype] (default {!Dtype.Weak_int}) and
    role [axis_type] (default {!Axis_type.Loop}). A {!Axis_type.Loop} range runs
    its trips in turn, and a {!Axis_type.Weak} range promises that they are
    independent. A loop ordered after effects has its bound ordered after them
    ({!after}). *)

val loop : int -> t
(** [loop axis] is the unbounded {!Axis_type.Loop} of identity [[axis]], which a
    backedge ({!Op.Backedge}) repeats. Optimisations skip it. *)

val copy_range : int -> t -> t
(** [copy_range n r] is copy [n], at least [1], of the range [r]: a loop of its
    own, of [r]'s bound and role, that nests where [r] does. Its identity is
    [r]'s with [-n] after it: a negative number after an identity's first marks
    a copy, and nothing else may extend an identity by one.

    Raises [Invalid_argument] if [r] is not a range or [n < 1]. *)

val special : sint -> string -> t
(** [special end_ name] is the hardware index [name], bounded by [end_]. *)

val wmma :
  ?upcast_axes:wmma_axis list * wmma_axis list * wmma_axis list ->
  t ->
  t ->
  acc:t ->
  dims:int * int * int ->
  threads:int ->
  t
(** [wmma a b ~acc ~dims ~threads] is the matrix multiply-accumulate of [a] and
    [b] into [acc]. *)

val reduce : t -> Op.t -> t list -> t
(** [reduce u op ranges] is the kernel reduction of [u] with [op] over [ranges].
*)

val get_idx : t -> t
(** [get_idx u] is [u] without its validity condition: [x] for
    [where c x invalid], and [u] for any other scalar. A stack's is the stack of
    its elements'. *)

val get_valid : t -> t
(** [get_valid u] is [u]'s validity condition: [c] for [where c x invalid],
    [false] for {!invalid}, and [true] for any other scalar. A stack's is the
    stack of its elements'. *)

val stage : ?opts:stage_opts -> t -> t list -> t
(** [stage ~opts u ranges] is the {!Op.Stage} of [u] over [ranges], into a
    buffer placed by [opts] if given. *)

(** {1:placement Placement} *)

val device : t -> device option
(** [device u] is where [u] lives: its argument's device for storage, copies and
    placed stages, its first source's for an {!Op.After} and another stage, and
    the first device of its sources otherwise. *)

val on_disk : t -> bool
(** [on_disk u] is [true] iff [u] lives on a disk device. *)

val copy_to_device : t -> device -> t
(** [copy_to_device u d] is the copy of [u] to [d].

    Raises [Invalid_argument] if [d] is a disk or [u]'s type is weak. *)

(** {1:movement Movement} *)

val base : t -> t
(** [base u] is [u] without its movements. *)

val storage_base : t -> t
(** [storage_base u] is the storage [u] targets: [base u] without bitcasts and
    {!Op.After}s. *)

(** The type for the arguments of movements. *)
type movement =
  | Reshape of sint list  (** The new shape. *)
  | Expand of sint list  (** The axes added in front. *)
  | Pad of (sint * sint) list
      (** Where each axis starts in the result, and the result's size. *)
  | Shrink of (sint * sint) list
      (** Where each axis starts in the source, and the result's size. *)
  | Permute of int list  (** The source axis of each result axis. *)

(** {1:storage Storage}

    Sizes of storage are [int]s: a shape of more than [max_int] elements raises
    [Invalid_argument]. *)

val size_src : int option -> t
(** [size_src n] is the first source of a {!Op.Param}, {!Op.Buffer} or
    {!Op.Alloc} of [n] elements: the weak integer constant [n], or the empty
    {!Op.Stack} for a scalar ([None]). The size is never symbolic: storage of a
    symbolic size is a larger one shrunk. *)

val addrspace : t -> Dtype.addr_space option
(** [addrspace u] is the address space [u] lives in. A node of type [Void] holds
    no memory and lives in [Alu]. Storage lives where its argument places it,
    and binary data in [Global]. A constant, a variable, a range, a hardware
    index and a load, which brings a value into registers, live in [Alu]. An
    index, a cast, an {!Op.After}, a reduction and a movement live where their
    first source does. A stack, a matrix product and an elementwise operation
    live where those of their sources that live somewhere do, and nowhere
    ([None]) if those differ. Any other node, a copy, a stage or a call among
    them, lives nowhere: an address space places a kernel's values, and such a
    node is no kernel value. *)

val in_storage : t -> bool
(** [in_storage u] is [true] iff [u] is storage or a place in it: it lives in
    global memory, in a workgroup's shared memory or in registers. *)

val whole : t -> t
(** [whole p] is the parameter of the storage the {!Op.Param} [p] views, its
    second source, for a {e view}: a parameter of its own that a run of a buffer
    takes where a store stores into it or a copy or a stage reads it, so that
    the kernel's program does not depend on where the run starts. Any other node
    is its own [whole]. *)

val buf_uop : t -> t
(** [buf_uop u] is the storage node [u] accesses. *)

val is_virtual : t -> bool
(** [is_virtual u] is [true] iff [u] cannot back a buffer as it is: it has no
    device, or its type is weak. *)

val has_buffer_identity : ?after_ok:bool -> t -> bool
(** [has_buffer_identity ~after_ok u] is [true] iff [u] names storage, through
    reshapes and, if [after_ok], an {!Op.After}: a definition of global, local
    or register memory. *)

val unique_num : unit -> int
(** [unique_num ()] is a slot number no other call returns. *)

val take_unique : int -> unit
(** [take_unique n] makes every number {!unique_num} returns afterwards greater
    than [n]. Once [max_int] is taken, a later number is unspecified: no number
    is left.

    Raises [Invalid_argument] if [n] is [max_int]. *)

val new_buffer :
  ?slot:int -> ?phase:int -> ?align:int -> device -> int -> Dtype.t -> t
(** [new_buffer ~slot ~phase ~align d size dt] is a {!Op.Buffer} of [size]
    elements of [dt] on [d], in [slot] (default {!unique_num}), whose first
    element lies [phase] bytes past a multiple of [align] (defaults [0] and
    [16]; see {!type-param_arg}). A given [slot] is taken ({!take_unique}), so
    {!unique_num} returns a greater number afterwards. [slot] must not be a
    number {!unique_num} returned for another buffer: buffers equal in slot,
    size, type, device, phase and alignment are one node and one storage.

    Raises [Invalid_argument] if [dt] is weak, [slot] is [max_int], or [phase]
    and [align] are not as {!val-param_arg} takes them. *)

(** {1:variables Variables} *)

val variable : ?dtype:Dtype.t -> string -> Dtype.value -> Dtype.value -> t
(** [variable ~dtype name lo hi] is the scalar variable [name] of type [dtype]
    (default {!Dtype.Weak_int}) ranging over [lo] to [hi]. *)

val expr : t -> string
(** [expr u] is the name of the parameter or buffer [u], [p] and its slot for
    one without a name or with the empty name, or [e] and its slot for an
    {!Op.Extern}.

    Raises [Invalid_argument] if [u] is none of these. *)

(** {1:symbolic Divisibility} *)

val const_factor : t -> Bigint.t
(** [const_factor u] is a known integer that divides every value [u] takes as an
    unbounded integer, which a weak integer's values are; a committed integer
    that wraps may take others, as [x * 3] at {!Dtype.Int8} takes [44] at
    [x = 100]. *)

val pop_const : ?op:Op.t -> t -> t * Dtype.const
(** [pop_const ~op u] is [(x, c)] for [u = op x c] with [c] a constant, and
    [(u, identity_element op)] otherwise. [op] defaults to {!Op.Add}. *)

(** {1:calls Calls} *)

val body : t -> t
(** [body c] is the body the call [c] calls.

    Raises [Invalid_argument] if [c] is not a call. *)

val src_without_body : t -> t list
(** [src_without_body u] is a call's arguments, and any other node's sources. *)

val opaque_call_bodies : Op.Set.t
(** [opaque_call_bodies] is the operations a call body can have: {!Op.Sink},
    {!Op.Program}, {!Op.Linear}, {!Op.Store} and {!Op.Native}. *)

val is_inline_call : t -> bool
(** [is_inline_call u] is [true] iff [u] is a call of a sink whose argument is
    {!No_arg}, and is not compiled on its own ({!call}'s [precompile]). *)

(** The type for what a native returns. *)
type returns =
  | Like of t
      (** A value of the type and shape of a node, such as a parameter of that
          shape and type ({!Shape.param}). *)
  | Scalar of Dtype.t  (** A scalar of a type; {!Dtype.Void} is nothing. *)

val native : ?returns:returns -> ?writes:int list -> code -> t
(** [native ~returns ~writes code] is [code], which a {!call} runs outside the
    graph. It returns [returns], or nothing without it. Its one source, if any,
    states what it returns: the node of {!Like}, or a {!Op.Param} of slot [-1]
    and the type of {!Scalar}. A call of it is taken to write the arguments at
    the positions [writes], or every argument if none are given.

    Raises [Invalid_argument] if [returns] is [Scalar] of a weak type. *)

val ins : ?dtype:Dtype.t -> ?regs:t list -> t -> string -> t list -> t
(** [ins ~dtype ~regs u code srcs] is the instruction [code] applied to [u] and
    [srcs]: a {!call} of [native (Instruction code)] on them. It returns [dtype]
    (default [u]'s type); with [regs], the registers it defines, it returns the
    first, cast to [dtype], ordered after the others. *)

val call : ?precompile:bool -> ?inline:bool -> t -> t list -> t
(** [call ~inline body args] calls [body] on [args]; a call of code in the
    target's language is written into its reader if [inline] (default [false]).
    The call has the type and the shape of [body]. Given one state of storage at
    an argument [body] writes ({!Shape.written_params}) and at another, it reads
    that state at the other as it was before the call, as [memmove] reads its
    source. A call compiled on its own takes storage and a run of its elements
    as they are, wherever the run starts, where that start fits its parameter
    ({!Shape.fits_start}), a row a loop moves along among them, and reads a copy
    of most other arguments, made once before a loop around the call; scheduling
    refuses one it would copy where the call writes it, and a constant
    ({!Rangeify.get_kernel_graph}). In a loop, an argument the call only reads
    that reads a state the loop writes, or a later one, is computed as each trip
    starts, each read in it taking its own state: a state older than the one the
    loop is listed over as it was. A value that moves with the loop and is no
    row of storage, or that reads, at a state the loop writes or a later one, a
    join over other writes of that storage, is refused.

    Raises [Invalid_argument] if [body] cannot be called ({!opaque_call_bodies})
    or a range leaks out of it. *)

(** {1:elementwise Elementwise} *)

(** Elementwise operations.

    Nodes ({!Ops}) and patterns ({!Upat}) share them. On nodes, a binary
    operation first promotes its operands to their least upper type
    ({!Dtype.least_upper}), a weak constant staying weak; the node's shape is
    their broadcast shape ({!broadcast_shape}). On patterns, each builds the
    pattern of the node the operation builds. *)
module type Elementwise = sig
  type t

  val alu : t -> Op.t -> t list -> t
  (** [alu x op rest] is the operation [op] on [x :: rest] as given. *)

  val cast : t -> Dtype.t -> t
  (** [cast x dt] is [x] converted to [dt], or [x] if it is of type [dt]. *)

  (** {2:arith Arithmetic}

      [add], [mul], [lt], [eq], [maximum], [bitwise_and], [bitwise_or],
      [bitwise_xor], [shl] and [shr] are {!Op.Add}, {!Op.Mul}, {!Op.Cmplt},
      {!Op.Cmpeq}, {!Op.Max}, {!Op.And}, {!Op.Or}, {!Op.Xor}, {!Op.Shl} and
      {!Op.Shr} of their promoted operands. [reciprocal], [trunc], [sqrt],
      [exp2] and [log2] are {!Op.Recip}, {!Op.Trunc}, {!Op.Sqrt}, {!Op.Exp2} and
      {!Op.Log2} of their operand. The others are built from these. *)

  val add : t -> t -> t
  val mul : t -> t -> t
  val lt : t -> t -> t
  val eq : t -> t -> t
  val maximum : t -> t -> t
  val bitwise_and : t -> t -> t
  val bitwise_or : t -> t -> t
  val bitwise_xor : t -> t -> t
  val shl : t -> t -> t
  val shr : t -> t -> t
  val reciprocal : t -> t
  val trunc : t -> t
  val sqrt : t -> t
  val exp2 : t -> t
  val log2 : t -> t

  val sub : t -> t -> t
  (** [sub x y] is [x + neg y]. *)

  val neg : t -> t
  (** [neg x] is [logical_not x] for booleans and [x * -1] otherwise. *)

  val div : ?rounding:[ `Trunc | `Floor ] -> t -> t -> t
  (** [div ~rounding x y] divides integers by {!Op.Truncdiv} or {!Op.Div} when
      rounding; otherwise it multiplies [x], as a float, by [y]'s reciprocal,
      then rounds as asked. *)

  val mod_ : t -> t -> t
  (** [mod_ x y] is the remainder of [div ~rounding:`Floor x y]. *)

  val fmod : t -> t -> t
  (** [fmod x y] is the remainder of [div ~rounding:`Trunc x y]. *)

  val floor : t -> t
  (** [floor x] is [trunc x], less one where that is above [x]. *)

  val pow : t -> t -> t
  (** [pow x y] is {!Op.Pow} of [x] and [y]: promoted to a common type, but for
      an integer [x] and a weak integer [y], which keeps its value at no width
      ({!Op.Pow}'s exponent is a number).

      Raises [Invalid_argument] if the promoted type is not a float and [y] is
      the weak literal of a negative integer: an integer's negative power is no
      integer but for [1] and [-1], and a literal shows that where the power is
      written. An exponent of a committed type is no literal and does not raise:
      the power truncates toward [0] ({!exec_alu}). *)

  val gt : t -> t -> t
  (** [gt x y] is [lt y x]. *)

  val le : t -> t -> t
  (** [le x y] is [logical_not (gt x y)]. *)

  val ge : t -> t -> t
  (** [ge x y] is [logical_not (lt x y)]. *)

  val ne : t -> t -> t
  (** [ne x y] is [logical_not (eq x y)]. *)

  val logical_not : t -> t
  (** [logical_not x] is [eq (cast x Bool) false]. *)

  val bitwise_not : t -> t
  (** [bitwise_not x] is [logical_not x] for booleans, and [x] xor all ones
      otherwise. *)

  val where : t -> t -> t -> t
  (** [where c x y] is [x] where [c] holds and [y] elsewhere. *)

  val minimum : t -> t -> t
  (** [minimum x y] is [neg (maximum (neg x) (neg y))] for floats; for integers,
      the same through an order-reversing xor. *)

  (** Operators, for local opening: [O.(x + int 4 * y)]. Each is the function of
      the same meaning: [+] is {!add}, [//] is [div ~rounding:`Floor], [%] is
      {!mod_}, [<>] is {!ne}, [land], [lor], [lxor] and [lnot] are the bitwise
      operations, [lsl] and [lsr] the shifts. *)
  module O : sig
    val int : int -> t
    (** [int n] is the weak literal [n]. *)

    val float : float -> t
    (** [float x] is the weak literal [x]. *)

    val bool : bool -> t
    (** [bool b] is the literal [b]. *)

    val ( + ) : t -> t -> t
    val ( - ) : t -> t -> t
    val ( * ) : t -> t -> t
    val ( / ) : t -> t -> t
    val ( // ) : t -> t -> t
    val ( % ) : t -> t -> t
    val ( ~- ) : t -> t
    val ( < ) : t -> t -> t
    val ( > ) : t -> t -> t
    val ( <= ) : t -> t -> t
    val ( >= ) : t -> t -> t
    val ( <> ) : t -> t -> t
    val ( land ) : t -> t -> t
    val ( lor ) : t -> t -> t
    val ( lxor ) : t -> t -> t
    val lnot : t -> t
    val ( lsl ) : t -> t -> t
    val ( lsr ) : t -> t -> t
  end
end

include Elementwise with type t := t

val bitcast : t -> Dtype.t -> t
(** [bitcast x dt] reinterprets [x]'s bits as [dt], or is [x] if it is of type
    [dt].

    Raises [Invalid_argument] if either type is weak. *)

val commit_dtype : t -> Dtype.t
(** [commit_dtype x] is the type [x] is stored as: a weak integer commits to the
    narrowest type holding its bounds ({!Dtype.commit_int}), a weak float to its
    default ({!Dtype.strong}).

    Raises [Invalid_argument] if [x] is a weak integer whose bounds are one
    value no 64-bit integer holds. *)

val widens : t -> bool
(** [widens x] is [true] iff [x] casts its source to a type of more bytes that
    holds every value of it ({!Dtype.can_lossless_cast}), as bfloat16 to
    float32, neither type being boolean or weak. *)

val element_size : t -> int
(** [element_size x] is the size in bytes of one of [x]'s elements.

    Raises [Invalid_argument] if [x]'s type is weak. *)

val contiguous : t -> t
(** [contiguous x] is [x] materialised into a buffer of its own on its device,
    one no pass removes ({!Whole}): [x] itself if it is weak, already staged,
    placed nowhere, or storage. *)

val usum : t -> t list -> t
(** [usum x ys] is the sum of [x :: ys]. *)

val uprod : t -> t list -> t
(** [uprod x ys] is the product of [x :: ys]. *)

val uand : t -> t list -> t
(** [uand x ys] is the bitwise and of [x :: ys], their conjunction if they are
    boolean. *)

(** {1:patterns Patterns} *)

(** Patterns.

    A pattern describes nodes by their operation, type, argument and sources,
    and names the nodes it matches. A pattern that uses a name twice matches
    only where both uses name one node. *)
module Upat : sig
  type node := t

  type t
  (** The type for patterns. *)

  val v :
    ?op:Op.Set.t ->
    ?dtype:Dtype.t list ->
    ?src:t list ->
    ?perm:t list ->
    ?each:t ->
    ?allow_any_len:bool ->
    ?arg:arg ->
    ?name:string ->
    ?early_reject:Op.t list ->
    unit ->
    t
  (** [v ()] matches the nodes of an operation in [op], a type in [dtype] and
      argument [arg], each when given. Sources are matched in order by [src], in
      any order by [perm], or each by [each]; [src] and [perm] require exactly
      as many sources unless [allow_any_len]. [name] names the node matched.
      [early_reject] is operations the node's sources must include for the
      pattern to be tried, by default the operation of each source pattern that
      has exactly one.

      Arguments compare as numbers do: [`Int 0], [`Float 0.] and [`Bool false]
      are equal, and so are two NaNs.

      Raises [Invalid_argument] if more than one of [src], [perm] and [each] is
      given. *)

  val op :
    ?dtype:Dtype.t list ->
    ?src:t list ->
    ?perm:t list ->
    ?each:t ->
    ?allow_any_len:bool ->
    ?arg:arg ->
    ?name:string ->
    ?early_reject:Op.t list ->
    Op.t ->
    t
  (** [op o] is [v ~op:(Op.Set.of_list [o]) ()]. *)

  val wild : t
  (** [wild] is [v ()], which matches any node. *)

  val var : ?dtype:Dtype.t list -> string -> t
  (** [var ~dtype name] matches any node of a type in [dtype], named [name]. *)

  val cvar : ?dtype:Dtype.t list -> ?arg:Dtype.const -> string -> t
  (** [cvar ~dtype ~arg name] matches a constant of a type in [dtype] and of
      value [arg], each when given, named [name]. *)

  val const : ?dtype:Dtype.t list -> Dtype.const -> t
  (** [const ~dtype c] matches the constant [c]. *)

  val any : t list -> t
  (** [any ps] matches what any of [ps] matches. *)

  val named : string -> t -> t
  (** [named name p] is [p] naming the node it matches [name]. *)

  val or_casted : ?name:string -> t -> t
  (** [or_casted p] matches [p] or a cast of it. *)

  val or_bitcasted : ?name:string -> t -> t
  (** [or_bitcasted p] matches [p] or a bitcast of it. *)

  val f :
    ?dtype:Dtype.t list ->
    ?name:string ->
    ?arg:arg ->
    ?allow_any_len:bool ->
    t ->
    Op.t ->
    t
  (** [f p o] matches the node [o] of the one source [p] matches. [f p Cast]
      matches a cast of [p] to any type. *)

  val broadcast : ?name:string -> t -> t
  (** [broadcast p] matches a stack whose sources each match [p]. *)

  (** The patterns from [sink] to [backedge] match the operation of their name
      on sources that the given patterns match in order, exactly as many unless
      [allow_any_len]. The given patterns are [ps] for [sink ps], [p], [loop]
      and [cond] for [backedge], and [p] then the list for the others.
      [reduce ~op] matches a reduce by [op] that reduces no leading axes.
      [reduce] and [after] require [p]'s types. *)

  val sink : ?name:string -> t list -> t
  val index : ?name:string -> ?allow_any_len:bool -> t -> t list -> t
  val load : ?name:string -> ?allow_any_len:bool -> t -> t list -> t
  val store : ?name:string -> ?allow_any_len:bool -> t -> t list -> t

  val reduce :
    ?name:string -> ?op:Op.t -> ?allow_any_len:bool -> t -> t list -> t

  val after : ?name:string -> ?allow_any_len:bool -> t -> t list -> t
  val end_ : ?name:string -> ?allow_any_len:bool -> t -> t list -> t

  val bitcast : ?dtype:Dtype.t -> t -> t
  (** [bitcast ~dtype p] matches a bitcast of [p], to [dtype] if given. *)

  include Elementwise with type t := t
  (** Commutative operations match their operands in either order, and the
      literals of {!O} match constants of any type ({!cvar}). [cast p dt] is [p]
      if [p] requires exactly [dt]. The operators [//] and [%] match {!Op.Div}
      and {!Op.Mod}. *)

  include module type of O
  (** The operators are also at the top, so that [Upat.(var "x" + cvar "c")]
      reads as the pattern it builds. *)

  val match_ : t -> node -> (string * node) list list
  (** [match_ p u] is the naming of each way [p] matches [u], in order: the
      alternatives of {!any} in turn, the orderings of a commutative operation's
      operands in the order of their permutations, the first operand varying
      slowest, and each source's namings before the next source's; [[]] if [p]
      does not match. Ways that differ only within a part of [p] that names
      nothing give one naming. *)
end

(** Pattern matchers.

    An ordered list of rules, each a pattern and a function of the nodes it
    names. Matching a node tries the rules in order and is the first result. A
    matcher is typed by the context its rules read, ['ctx], and by its results,
    ['r]. A rewriter's results are nodes; a fold's are anything else, such as
    verdicts or text. *)
module Pattern_matcher : sig
  type node := t

  type ('ctx, 'r) rule
  (** The type for rules. *)

  val rule : Upat.t -> ((string -> node) -> 'r option) -> ('ctx, 'r) rule
  (** [rule p f] is [f m] for a node [p] matches, where [m name] is the node [p]
      names [name]. [m] raises [Invalid_argument] on a name the match did not
      bind. *)

  val rule_ctx :
    Upat.t -> ('ctx -> (string -> node) -> 'r option) -> ('ctx, 'r) rule
  (** [rule_ctx p f] is {!val-rule}, with the context passed to [f]. *)

  type ('ctx, 'r) t
  (** The type for pattern matchers. *)

  val v : (unit -> ('ctx, node) rule list) -> ('ctx, node) t
  (** [v rules] is the rewriter of the rules [rules ()] returns, which it calls
      on its first rewrite. Domains that make the first rewrite in parallel may
      each call [rules ()]; all of them use the one result the matcher keeps. A
      rule declines by returning [None] or the node it matched; the next rule is
      then tried.

      The first rewrite raises [Invalid_argument] if a rule's pattern has no
      operation. *)

  val fold : (unit -> ('ctx, 'r) rule list) -> ('ctx, 'r) t
  (** [fold rules] is the matcher of the rules [rules ()] returns, which it
      calls on its first rewrite as {!v} does, for results of any type. A rule
      declines by returning [None].

      The first rewrite raises [Invalid_argument] if a rule's pattern has no
      operation. *)

  val append : ('ctx, 'r) t -> ('ctx, 'r) t -> ('ctx, 'r) t
  (** [append m0 m1] tries [m0]'s rules, then [m1]'s, each declining as its
      matcher says. *)

  val concat : ('ctx, 'r) t list -> ('ctx, 'r) t
  (** [concat ms] tries the rules of [ms] in order. *)

  val with_ctx : (unit, 'r) t -> ('ctx, 'r) t
  (** [with_ctx m] is [m], ignoring the context, for appending to matchers that
      read one. *)

  val rewrite : ('ctx, 'r) t -> 'ctx -> node -> 'r option
  (** [rewrite m ctx u] is the result of the first rule of [m] that matches [u]
      and does not decline, trying the namings of each pattern in
      {!Upat.match_}'s order. *)
end

(** {1:rewrite Rewriting} *)

exception Bottom_up_gate
(** Raised by a rule before the sources ({!Before_sources}, {!Around_sources}'s
    [before]) under {!Fixed_point} to keep the node it last produced and leave
    its sources unvisited. Raised by a rule after the sources, or under {!Once},
    it escapes {!graph_rewrite}. *)

(** The type for how often a rewrite applies its rules to a node and its
    results. *)
type pass =
  | Fixed_point
      (** A rule before the sources rewrites a node until none applies, and the
          sources of the result are then rewritten. A node that a rule after the
          sources rewrites, or that is rebuilt on rewritten sources, is
          rewritten again in turn, to a fixed point. *)
  | Once
      (** A rule rewrites a node at most once, and its result is never rewritten
          again: a node that a rule before the sources rewrites is replaced and
          its sources are left as they are. *)

(** The type for the rules of a rewrite and when they meet a node. *)
type 'ctx rules =
  | After_sources of ('ctx, t) Pattern_matcher.t
      (** Rewrites each node once its sources are rewritten. *)
  | Before_sources of ('ctx, t) Pattern_matcher.t
      (** Rewrites each node before its sources. *)
  | Around_sources of {
      before : ('ctx, t) Pattern_matcher.t;
      after : ('ctx, t) Pattern_matcher.t;
    }
      (** Rewrites each node with [before] before its sources and with [after]
          once they are rewritten. *)

val graph_rewrite : calls:calls -> pass:pass -> ctx:'ctx -> t -> 'ctx rules -> t
(** [graph_rewrite ~calls ~pass ~ctx u rules] is [u] rewritten by [rules] as
    [pass] says: each node is rebuilt on its rewritten sources and rewritten by
    the first rule that applies, and shared nodes stay shared. A call's body is
    rewritten with its arguments under [Enter], and left alone under [Skip].

    A where of a committed type whose rebuild on its sources derives a weak
    type, as a weak constant beside an [`Invalid] does, has its weak constant
    branches committed at the where's type; a weak branch that is not a constant
    stays weak.

    Raises [Invalid_argument] if a {!Fixed_point} rewrite does not terminate: a
    rule before the sources cycles, a node's rewrite depends on itself, or more
    rewrites are under way, or follow each other at one node before its sources,
    than [u] has nodes and {!Setting.rewrite_stack_limit} together. Raises
    {!Bottom_up_gate} as that exception's description says. *)

val substitute :
  ?extra_pm:(t Tbl.t, t) Pattern_matcher.t ->
  calls:calls ->
  pass:pass ->
  t ->
  (t * t) list ->
  t
(** [substitute ~calls ~pass u subs] is [u] with each node of [subs] replaced by
    its pair, top-first, rewriting with [extra_pm] as well, which reads the
    substitution, and treating calls and results as {!graph_rewrite} does. Nodes
    paired with themselves are ignored. *)

type rerun
(** The type for a range that no longer runs: what its readers read instead, and
    the ranges that run instead. *)

val split_loop : t -> outer:t list -> start:t -> t -> rerun
(** [split_loop r ~outer ~start inner] runs [r] as the ranges [outer] and in
    them [inner]: [r] is [start + inner]. [start] is computed from [outer], as
    [o * 4] for a tile of 4 trips, or [inner]'s bound where tiles differ. *)

val digits : t list -> t -> (t * t) list
(** [digits rs t] is each of the nested ranges [rs], outermost first, with where
    it stands at trip [t] of the nest. The outermost takes no remainder: past
    the nest's last trip, it is past its bound. *)

val join_loops : t list -> t -> rerun list
(** [join_loops rs n] runs the nested ranges [rs], outermost first, as the one
    range [n] of as many trips: each is its {!digits} at [n]. *)

val on_threads : t -> t -> rerun
(** [on_threads r at] runs [r] on a launch's threads, where it stands at [at]:
    as the thread axes that [at] runs in.

    Raises [Invalid_argument] if [at] runs in a range of another role. *)

val rerun : t -> rerun list -> t
(** [rerun u rs] is [u] with each range of [rs] run as it says: a reduce or an
    {!Op.End} that closes the range closes those that run instead, and any other
    node reads its place. All run at once: a range of [rs] in what another reads
    or runs instead stays. *)

val at_trip : t -> (t * t) list -> t
(** [at_trip u trips] is [u] in one trip of the ranges of [trips]: where [u]
    reads one, it reads its pair, which may read the range itself. A range that
    a node inside [u] closes, a {!Op.Reduce} or an {!Op.End}, is that node's
    own: under the node it stays.

    Raises [Invalid_argument] if a node inside [u] closes a range that the pair
    of another range read under it reads: the pair would read the node's trips.
*)

val assuming : t -> (t * t) list -> t
(** [assuming u subs] is [u] with each node of [subs] replaced by its pair, as
    {!substitute} does outside calls, for a fact that holds only where [u] is
    read. A range that a node inside [u] closes is that node's own, as in
    {!at_trip}: under the node, what reads the range stays. So does each range
    that [subs] does not replace, bound included, since a loop is one loop
    wherever it is read. *)

val hold : t -> (t * (Dtype.value * Dtype.value)) list -> (t * t) list
(** [hold u values] pairs each value of [values], given with its least and
    greatest value, with a scalar parameter that stands for it while [u] is
    rewritten: of the value's type and those bounds, and no parameter that [u]
    or a value reads, whatever the program names its own. Replace the values by
    {!substitute} or {!assuming}, and put them back by {!release}. *)

val release : t -> (t * t) list -> t
(** [release u held] is [u] with each value of [held] in place of its parameter
    ({!hold}), as it was: what a value reads is not rewritten. *)

val pm_substitute : (t Tbl.t, t) Pattern_matcher.t
(** [pm_substitute] replaces each node its context maps by its image. *)

val pm_flatten_linear : (unit, t) Pattern_matcher.t
(** [pm_flatten_linear] inlines each {!Op.Linear} among the sources of an
    {!Op.Linear} into it. *)

(**/**)

(* The properties [Shape] computes, kept in each node's memos, the shape filled
   bottom-up: only it computes them. *)

val memoized_shape : compute:(t -> sint list option) -> t -> sint list option
val memoized_movement : compute:(t -> movement) -> t -> movement

(* The helpers that [Shape] and later modules share with this one. *)

val invalid_argf : ('a, unit, string, 'b) format4 -> 'a

val reject : t -> ('a, unit, string, 'b) format4 -> 'a
(** [reject sink fmt ...] raises [Invalid_argument] for the kernel [sink], which
    its builder made wrong. The message names it and gives the reason [fmt ...].
*)

val refuse : t -> ('a, unit, string, 'b) format4 -> 'a
(** [refuse sink fmt ...] raises [Invalid_argument] for the kernel [sink], which
    tolk made wrong. The message names it, gives the reason [fmt ...] and asks
    for a report. *)

val repr_tuple : string list -> string
val repr_const : [< Dtype.const ] -> string
val repr_dtype : Dtype.t -> string
val repr_sint : sint -> string
val repr_shape : sint list -> string
val equal_sint : sint -> sint -> bool
val equal_shape : sint list -> sint list -> bool
val align_left : sint list list -> sint list list
val first : Op.t -> t list -> t
val param_arg_of : t -> param_arg

val free_slot : Op.t list -> t list -> int
(** [free_slot ops nodes] is one more than the greatest slot of the nodes of
    [nodes] whose operation is in [ops], and [0] if there are none.

    Raises [Invalid_argument] if such a node's argument is not a
    {!type-param_arg}. *)

val weak_storage : Dtype.t -> unit
val dedup_nodes : t list -> t list
val as_value : Dtype.const -> Dtype.value
val integer : Dtype.const -> Bigint.t
