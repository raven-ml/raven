(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What nx's suites and benches share. *)

val row : int -> (string * int * int) option
(** [row code] is the row of the dtype [code] in [nx_dtype.h], as its name, bits
    and kind (the index of the kind in [enum nx_kind]), or [None] if no dtype
    has the code. *)

val decode : int -> int -> int
(** [decode code c] is the binary32 bits of the code [c] of the narrow float
    dtype [code], read by [nx_dtype.h]'s decoder, which kernels call. *)

val of_int64 : int -> int64 -> int
(** [of_int64 code v] is the bits a store of [v] writes into an element of the
    narrow float dtype [code], through [nx_dtype.h]'s conversions from 64-bit
    integers. *)

val of_uint64 : int -> int64 -> int
(** [of_uint64 code v] is {!of_int64} for the uint64 whose bits [v] holds. *)

val answers : (string * Nx_array.answer) list
(** [answers] is every answer, in its type's order, beside its name. *)

val pp_answer : Format.formatter -> Nx_array.answer -> unit
(** [pp_answer] formats an answer's name. *)

val codes : unit -> int array
(** [codes ()] is [nx_array.h]'s codes in the order of {!Nx_array.answer}'s
    constructors: [NX_OK], [NX_DECLINED], [NX_DTYPE] and on. *)

val max_numel : unit -> int
(** [max_numel ()] is [nx_array.h]'s [NX_MAX_NUMEL]. *)

val code : Nx_array.answer -> int
(** [code a] is the integer OCaml represents [a] by, which C reads. *)

val descriptor : ('v, 's) Nx_array.t -> int array
(** [descriptor a] is the descriptor [nx_read] fills for [a], read for
    reading: its rank, flags and offset, then its extents and strides. It
    fails if [nx_read] refuses [a]. *)

val add : 'z -> 'x -> 'y -> Nx_array.answer
(** [add z x y] is a float32 kernel through [nx_read] and [nx_coalesce]: it
    stores [x + y] into [z] and answers as a kernel does. Its operands are
    untyped, as an array built from parts can be. *)

val read_all : Nx_array.any array -> Nx_array.answer
(** [read_all arrays] reads [arrays] through [nx_read], the first for writing
    and the others for reading, and ends the read it admits: [nx_read]'s
    answer. At most [Nx_array.max_operands + 1] arrays, one past the most
    [nx_read] reads. *)

val copy_into :
  ('v, 's) Nx_array.t -> ('v, 's) Nx_array.t -> Nx_array.answer
(** [copy_into dst src] is the gather {!Nx_array.copy} runs, into [dst], any
    written operand of [src]'s dtype and shape: it copies [src]'s elements into
    [dst] through [nx_read] and answers as a kernel does. *)

val of_array_into : ('v, 's) Nx_array.t -> 'v array -> Nx_array.answer
(** [of_array_into a xs] is the store {!Nx_array.of_array} runs, into [a], any
    array of [Array.length xs] elements: it writes [xs] in C order of indices
    through [nx_read] and answers as a kernel does. *)

val collect : ('v, 's) Nx_array.t -> Nx_array.answer
(** [collect a] reads [a] through [nx_read], empties the minor heap and compacts
    the major one while it holds the read, then calls [nx_done]. *)

val int16_at :
  int ->
  int ->
  (int, Bigarray.int16_signed_elt, Bigarray.c_layout) Bigarray.Genarray.t
(** [int16_at k n] is a bigarray of [n] int16, at most 120, over memory [k]
    bytes past a 16-byte boundary, [k] at most 16: misaligned for its elements
    if [k] is odd. Every call shares the same memory. *)

val io_device : unit -> Rig.t
(** [io_device ()] is an io device whose regions are bigarrays: memory the
    host does not address. It makes no memory: its buffers are regions given
    to it ({!Rig.Buffer.of_io}). *)

val read_only : int -> Rig.Buffer.t
(** [read_only n] is a buffer of [n] zero bytes on {!io_device} whose memory
    is [Read]. *)

val on_io : ('v, 's) Nx_array.t -> ('v, 's) Nx_array.t
(** [on_io a] is an array of [a]'s dtype and layout on {!io_device}, over a
    copy of the bytes of [a]'s buffer, whose memory admits writes. *)

val mapped_region :
  int ->
  Rig.Buffer.t
  * (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
(** [mapped_region n] is a buffer of [n] zero bytes on {!io_device} over a
    region whose pages the host maps, and that region: the bigarray its
    memory lies in, which a borrow maps. *)

val mapped_read_only : ('v, 's) Nx_array.t -> ('v, 's) Nx_array.t
(** [mapped_read_only a] is an array of [a]'s dtype and layout on
    {!io_device}, over a copy of the bytes of [a]'s buffer in a region whose
    pages the host maps, from the start of a page, whose memory admits only
    [Read]. A borrow maps it on a device whose driver maps host pages. *)

val off_host : unit -> Rig.t
(** [off_host ()] is a device whose memory the host does not address and
    which runs its own work as it arrives ({!Rig_support.Polled}, without
    [host_visible], with [runs] [`Itself]). *)

val off_host_allocations : unit -> int
(** [off_host_allocations ()] is the number of allocations asked of
    {!off_host}'s driver so far. *)

(** A device over host memory whose work runs only when a wait sleeps on it, as
    a device still running work does until the host waits for it. A submit
    queues its C calls; its driver's sleep, or its stop, runs every queued C
    call in order and then shows the last value in its word. The host addresses
    its memory, and it maps host memory that starts on a page
    ({!Rig.Buffer.borrow}). *)
module Late : sig
  type t
  (** The type for a Late device's driver state. *)

  val open_ : string -> Rig.t * t
  (** [open_ name] opens a fresh Late device named [name]. *)

  val fault : t -> string -> unit
  (** [fault d why] makes [d]'s sleeps raise its driver's [Fault why] from now
      on, which loses the device in the wait that sleeps. *)

  val allocations : t -> (count:int * last:Rig.memory option)
  (** [allocations d] is the number of regions [d]'s driver allocated, and the
      kind of memory rig asked for the latest, [None] before the first. *)
end

val write : Rig.Buffer.t -> string -> unit
(** [write b s] submits, on [b]'s device, work that writes [b] and stores the
    bytes of [s] at [b]'s first byte, a Late device's C call. On a Late device
    the bytes are there once a wait for [b] slept. *)

(** {1:distances Distances}

    windtrap orders NaN below every float, so a bound on a bare
    [Float.abs (r -. ref)] passes a NaN result. *)

val float_rank : width:int -> int64 -> int64
(** [float_rank ~width bits] is the position of a float with the given sign and
    magnitude bits in increasing order. [+0.] is at [0L] and [-0.] at [-1L]. The
    low [width] bits hold the encoding, the rest are zero. *)

val rank_gap : int64 -> int64 -> int
(** [rank_gap a b] is the distance between two ranks, capped at [max_int]. *)

val gap : float -> float -> float
(** [gap r ref] is the distance from [ref] to [r] that a bound checks: [0.]
    where both are NaN or both are the same infinity, [infinity] where one is
    NaN and the other is not, or where an infinity differs from the other value,
    and [Float.abs (r -. ref)] otherwise. So, for a finite [b],
    [at_most ~than:b (gap r ref)] fails on a NaN [r], and where one value is
    infinite and the other is not that infinity; an infinite [b] passes every
    gap. *)

val complex_gap : Complex.t -> Complex.t -> float
(** [complex_gap z ref] is [Float.hypot] of the {!gap}s of [z]'s and [ref]'s
    real parts and of their imaginary parts: [|z - ref|] where every part is
    finite. *)

(** {1:probes Probes} *)

val probe_bytes : ('v, 's) Nx_array.Dtype.t -> int array
(** [probe_bytes dt] is the little-endian bytes of elements of [dt] on which a
    conversion that is not exact shows: every bit pattern of a dtype of at most
    16 bits, [0] and [1] for a boolean. For a wider one, they are the integer
    bounds and neighbours of each narrower dtype, the integers past each float's
    significand, a half, [1] with the significand's last bit, the largest finite
    value, an infinity and a NaN; a complex128's parts are two neighbouring
    ones. *)
