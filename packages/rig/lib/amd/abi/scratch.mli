(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Scratch memory, which holds the private memory of kernels'
    work-items.

    A GPU gives each wave that runs with scratch a slice of one buffer, sized
    for the waves every compute unit runs concurrently ({!Gpu.scratch_slots}). A
    lane's share is the kernel's private segment
    ({!Code_object.kernel.private_segment}), at least 128 bytes, rounded up to
    the generation's granule of 16 bytes before GFX11 and 4 bytes from it. *)

val per_die : Gpu.t -> int -> int
(** [per_die g n] is the bytes of one die's share of the scratch buffer,
    [size g n / g.xccs]. *)

val size : Gpu.t -> int -> int
(** [size g n] is the bytes of the scratch buffer of [g] for kernels of [n]
    bytes per lane: a wave's 64 lanes, for every scratch slot of every
    compute unit of every die. *)

val tmpring : Gpu.t -> int -> int
(** [tmpring g n] is the word of [COMPUTE_TMPRING_SIZE] for kernels of [n] bytes
    per lane. It holds the size of a wave's scratch, in units of 1024 bytes
    before GFX11 and of 256 bytes from it, and the waves one die's scratch
    serves: every scratch slot of its compute units, divided among its shader
    engines from GFX11.

    Raises [Invalid_argument] if [g]'s GC has no such register, or if [n] is
    more than a lane's share of the most scratch the register's 64-lane wave
    field holds: 131056 bytes on GFX9, 131068 on GFX11 and 1048572 on
    GFX12. *)

val max_records : int
(** [max_records] is the most bytes of scratch a {!descriptor} gives a die,
    [2{^32} - 1]. *)

val descriptor : Gpu.t -> base:int -> int -> string
(** [descriptor g ~base n] is the 16 bytes of the buffer descriptor of the
    scratch buffer of [n] bytes at address [base], split evenly among [g]'s
    dies, [n / g.xccs] bytes each, as a queue that dispatches AQL packets hands
    it to kernels. A die's share is the descriptor's record count, the 32 bits
    of its third word ([NUM_RECORDS]), so [n / g.xccs] is at most
    {!max_records}. [base] is a 48-bit address.

    Raises [Invalid_argument] if [n] is negative, if [n / g.xccs] is more than
    {!max_records}, if [base] is negative or [2{^48}] or more, or if [g]'s GC
    has no buffer descriptor layout. *)
