(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Scatters whose target holds signalling NaNs, negative zeros and subnormals
    where no update lands, compiled on a set's first device. *)

type t = {
  dtype : Nx.Dtype.any;  (** [float16], [bfloat16] or [float32]. *)
  combine : Nx.combine;
  n : int;  (** The target's positions along the scattered axis. *)
  k : int;  (** The updates along it. *)
  transposed : bool;
      (** Whether the target is a transposed view, as the traced function reads
          it. *)
}
(** The type for cases. The target is [[n; 4; 4]], scattered along its first
    axis; every update lands on its first row. *)

val pp : Format.formatter -> t -> unit

val cases : t list
(** [cases] holds each 16-bit float and [float32] under each combine, of as many
    updates as positions, 4 and 40, each plain and transposed, and of 2000
    updates into 4 and into 64, which threads take in chunks: on a GPU, a thread
    to an element at 4, and to several at 64. *)

val law : ?batched:t list -> (module Nx.Devices) -> t -> unit
(** [law s c] checks that a scatter compiled on [s]'s first device, with no call
    evaluated, keeps the bits of each element of the target no update lands on,
    as {!Nx.scatter} states: its signalling NaNs of both signs, quiet NaNs,
    zeros of both signs, subnormals of both signs and numbers. It checks that
    the plan of 2000 updates is as {!cases} says.

    [law ~batched s] compiles the cases of [batched] (defaults to [[]]) eight to
    a program ({!Batch.law}); another case compiles alone. *)
