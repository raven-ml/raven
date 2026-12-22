(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Devices, kernel libraries and the witnesses nx's suites share. *)

val memory : int -> Rig.t
(** [memory k] is the software device [k], [0 <= k < 4], named ["m<k>"]: its
    memory is the host's and its work runs in this process
    ({!Rig.software}). *)

val devices : ?kernels:(module Nx_kernel.S) -> Rig.t list -> (module Nx.Devices)
(** [devices ?kernels ds] is {!Nx.devices}[ ?kernels ds] whose kernels raise on
    a call whose arrays do not fit it by {!Nx_kernel}'s rules, naming what does
    not. A set without kernels stays without. *)

(** nx.cpu, counting each call of its entries, named ["nx.test"]. *)
module Counting : sig
  include Nx_kernel.S

  val calls : unit -> int
  (** [calls ()] is the number of entry calls since the last {!reset}. *)

  val positions : unit -> int
  (** [positions ()] is the number of loop positions that the [map],
      [reduce] and [scan] calls since the last {!reset} computed. *)

  val products : unit -> int
  (** [products ()] is the number of products that the [contract] calls
      since the last {!reset} computed: each one's outputs times its
      contracted extent. *)

  val reset : unit -> unit
end

module Declining : Nx_kernel.S
(** nx.cpu, declining the one-node maps of [Add] and of a constant, named
    ["nx.test"]. *)

module Blocked : Nx_kernel.S
(** nx.cpu with a contraction association of its own, as
    {!Nx_kernel.S.contract} allows a library, named ["nx.blocks"]. A
    contraction of one contracting pair sums each block of 4096 products as
    nx.cpu sums it from [+0], and adds the blocks' sums in turn to [init],
    or to the first. Each sum is in [acc], rounded once into [dst]. A
    contraction of no products is nx.cpu's.

    Raises [Failure] for a contraction over several contracting pairs. *)

(** {1:nans NaN bits}

    An OCaml float holds a NaN quiet, so suites make a signalling NaN
    through its bits. A complex number's parts are each a float. *)

val signalled : ('v, 's) Nx_array.t -> ('v, 's) Nx_array.t
(** [signalled a] is a C-contiguous copy of [a] with each NaN made
    signalling where it stays a NaN: its quiet bit, the top bit of its
    fraction, cleared where the rest of its fraction is not zero. *)

val quieted : ('v, 's) Nx_array.t -> ('v, 's) Nx_array.t
(** [quieted a] is a C-contiguous copy of [a] with each NaN quieted, as
    {!Nx_array.Dtype.of_float} stores it: its quiet bit set, its sign and the
    rest of its payload kept. float8_e4m3fn's NaNs are quiet already. *)

val signalling :
  ('v, 's) Nx_array.Dtype.t -> int array -> 'v array -> ('v, 's, Nx.host) Nx.t
(** [signalling dt s data] is the host value of shape [s] holding [data] in
    C order, {!signalled}. *)

val signals : ('v, 's) Nx_array.Dtype.t -> 'v array -> bool
(** [signals dt data] is [true] iff [data] holds a NaN that {!signalled}
    makes signalling. *)

(** {1:allocation Allocation} *)

val words : (unit -> 'a) -> float
(** [words f] is the minor words one call of [f] allocates, the mean over a
    thousand calls after a first uncounted one. *)

(** {1:backtraces Backtraces} *)

val raised_in : (unit -> 'a) -> string
(** [raised_in f] is the base name of the file whose code raised what [f ()]
    raises, the first frame of its backtrace, with backtraces recorded while [f]
    runs; ["no exception"] if [f] returns. *)

(** {1:witnesses Witnesses and indices} *)

val pp_ints : Format.formatter -> int array -> unit
(** [pp_ints] formats an int array as [[2; 3]]. *)

val index : int array -> int -> int array
(** [index s k] is the index, one position per axis, of the element at
    position [k] in C order of a value of shape [s], for [0 <= k] below the
    product of [s]. *)

val placement : unit -> 'd Nx.Placement.t Windtrap.testable
(** [placement ()] is placements, equal by {!Nx.Placement.equal} and
    formatted by {!Nx.Placement.pp}. *)

val elements : ('v, 's) Nx_array.Dtype.t -> 'v list Windtrap.testable
(** [elements dt] is lists of [dt]'s elements, equal where they have one
    length and each two elements hold the same bits, any two NaNs equal
    whatever their bits; a complex number's parts compare each as a float. *)

val equal_elements : ('v, 's) Nx_array.Dtype.t -> 'v array -> 'v array -> unit
(** [equal_elements dt expected actual] asserts [equal (elements dt)] over
    the elements of [expected] and [actual]. *)

(** {1:remedies Remedies} *)

val remedied :
  by:string ->
  candidates:(string -> 'd Nx.Placement.t list) ->
  (string * 'd Nx.Placement.t) list ->
  ((string -> 'd Nx.Placement.t) -> 'a) ->
  'a
(** [remedied ~by ~candidates args run] is [run at] for the placements [at] of
    the arguments, starting at [args], once it returns. Each refusal of [run at]
    must read [by: name lies at p and is read at q; place (e) name] for an
    argument [name] of [args], its placement [p] at [at], and [q] the format of
    one of [candidates name] other than [p]; [run] is then called again with
    [name] there. An argument that [by] numbers is named ["operand 0"],
    ["operand 1"], …, and its remedy ends in the letter nx writes for it. It
    fails the test at a refusal that is not so, or that repeats an earlier one.
*)

(** {1:bits Bits to place} *)

val drawn :
  ('v, 's) Nx_array.Dtype.t ->
  int array ->
  ('v, 's, Nx.host) Nx.t Windtrap.Gen.t
(** [drawn dt s] is host values of [dt] and shape [s] over drawn bytes: NaN
    payloads, [-0.], subnormals, infinities and integer extremes among their
    elements. A boolean's byte holds [0] or [1]. *)

type bits = Bits : ('v, 's) Nx_array.t -> bits
(** The type for host arrays of any dtype. *)

val bits : bits Windtrap.Gen.t
(** [bits] is host arrays of shape [[r; c]] of a dtype of a byte or more, their
    bytes drawn, NaN payloads and [-0.] among them, laid out plainly,
    transposed, flipped on both axes, at stride 2 along columns, broadcast along
    rows or as windows over one axis, whose rows overlap. The generator chooses
    [128] by [130] with weight 2, [1] by [1] with weight 1, or two independent
    draws from [0], [1], [2], [3] and [5] with weight 5. *)

val large_bits : bits Windtrap.Gen.t
(** [large_bits] is {!bits} of [128] by [130] elements of 4 bytes or more:
    64 KiB or more. *)

val bytes : ('v, 's) Nx_array.t -> int array
(** [bytes a] is the bytes of [a]'s elements in C order of indices, each
    element's in memory order, read on the host. [a] must lie in memory the
    host addresses. *)

(** {1:laid Laid-out values}

    A value's elements read the same whatever its layout, but each layout takes
    another path through a kernel: offsets, negative strides, strides above one
    and broadcasts. *)

(** The type for layouts of a host value of a shape. *)
type layout =
  | C_order  (** C-contiguous. *)
  | At_offset  (** C-contiguous, one element into a base one longer. *)
  | Reversed  (** Reversed along every axis: negative strides. *)
  | Axes_reversed  (** A base of the axes reversed, transposed back. *)
  | Every_other
      (** The odd positions of a base of [2 d + 1] elements along the last axis,
          of extent [d]: an offset and a stride of two. *)
  | One_broadcast  (** One element, broadcast. *)

val pp_layout : Format.formatter -> layout -> unit
(** [pp_layout] formats a layout by its name. *)

val layouts : layout Windtrap.Gen.t
(** [layouts] draws each layout alike. *)

val laid :
  layout ->
  ('v, 's) Nx_array.Dtype.t ->
  int array ->
  'v array ->
  ('v, 's, Nx.host) Nx.t * 'v array
(** [laid l dt s data] is the host value of shape [s] laid out as [l] whose
    elements in C order are [data], and the elements it reads: [data], but under
    [One_broadcast], which reads [data.(0)] everywhere. A value of no element,
    and [Every_other] of a 0-d value, are [C_order].

    Raises [Invalid_argument] if [Array.length data] is not the product of [s].
*)

(** {1:ulps Distances in floats} *)

val ulps : (float, 's) Nx_array.Dtype.t -> float -> float -> float
(** [ulps dt r v] is the number of floats of [dt], float32 or float64, from [r]
    rounded to [dt] to [v], as nx.mli counts ulps: a neighbour is one away, and
    [-0.] and [+0.] are one apart. It is [0.] between two NaNs and [infinity]
    between a NaN and a number.

    Raises [Invalid_argument] if [dt] is another dtype. *)

val gap : float -> float -> float
(** [gap] is {!Nx_array_support.gap}: the distance a bound checks, infinite
    where exactly one value is NaN or an infinity differs from the other. *)

val complex_gap : Complex.t -> Complex.t -> float
(** [complex_gap] is {!Nx_array_support.complex_gap}: the hypot of the parts'
    {!gap}s. *)

val ulp : (float, 's) Nx_array.Dtype.t -> float -> float
(** [ulp dt x] is the unit in the last place of a finite [x] in [dt]'s format:
    the distance from a float of [x]'s binade to the next, the least subnormal
    at zero and below the least normal magnitude. *)

(** {1:goldens Goldens} *)

type row = {
  args : float array;  (** The arguments, each a float of the row's dtype. *)
  value : float;
      (** The exact value rounded to the dtype; an infinity where it rounds past
          the largest float. *)
  overflow : bool;  (** Whether [value] is such an infinity. *)
  extra : float;
      (** The row's last column where the golden has one, an inverse's condition
          number or a bound's scale; NaN otherwise. *)
}
(** The type for a golden's rows. *)

val read_golden : string -> (float, 's) Nx_array.Dtype.t -> row list
(** [read_golden file dt] reads the [dt] rows of a special function or
    derivative table in [file], relative to the executable. The header names the
    dtype column, the arguments, [f] and any extra column.

    Raises [Invalid_argument] unless [dt] is float32 or float64, and [Failure]
    if the table has no header or no row at [dt]. *)

val golden : string -> (float, 's) Nx_array.Dtype.t -> row list
(** [golden name dt] reads [name]'s rows as {!read_golden} does, from
    [golden/special/<name>.golden] beside the executable or, for ["log10"], from
    the table linked into this library. [gen/special.py] writes both. *)
