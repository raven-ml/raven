(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Functions of the host that kernels call at their address
    ({!Tolk.Ops.Address}). *)

open Tolk

val entry : Ops.t
(** [entry] is the address that a kernel calls, the variable ["entry"] of its
    run. *)

val called : unit -> int
(** [called ()] is the address of a function of six arguments [out], [a],
    [table], [small], [wide] and [x], an [int64], an [int32] and a [uint8]
    pointer, an [int32], an [int64] and an [int32]. It writes [7] at [a], and at
    [out] the [int64]s [table[1]], [small], [wide], [x] and how far its frame is
    past a multiple of 16 bytes. No register that it may write keeps what it
    held, but the vectors of a riscv64 whose C compiler does not target them. *)

val added : unit -> int
(** [added ()] is the address of the function that {!add_one} calls. It leaves
    registers as {!val-called} does. *)

val add_one : Ops.t -> int -> Ops.t
(** [add_one p bytes] is the call of {!entry}, where a run binds it to
    {!val-added}, that adds one to each of the [bytes] from [p], each wrapped to
    a byte. *)
