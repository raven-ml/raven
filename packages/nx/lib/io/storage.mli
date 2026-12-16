(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The bytes of a file, and values over them.

    A value over a file's bytes keeps the host's borrow of their buffer, which
    keeps them where the host reads them, a file's pages mapped, while the value
    is reachable. *)

type bytes =
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

(** {1:files Files} *)

val within : length:int -> pos:int -> int -> unit
(** [within ~length ~pos n] is [()] if the [n] bytes from byte [pos] lie in
    a file of [length] bytes.

    Raises {!Fail.Malformed} naming the file's end otherwise. *)

val string : Rig.Buffer.t -> pos:int -> int -> string
(** [string b ~pos n] is the [n] bytes of [b] from byte [pos].

    Raises {!Fail.Malformed} if they do not lie in [b]. *)

val host : Rig.Buffer.t -> Rig.Buffer.t
(** [host b] is [b]'s bytes on the host: the host's borrow of them, a file's
    pages mapped, or a copy where the host cannot borrow them. A range of a file
    is a {!Rig.Buffer.view}, whose [host] copies that range alone. *)

val read : Rig.Buffer.t -> (bytes -> 'a) -> 'a
(** [read b f] is [f] of the bytes of [host b] ({!Rig.Buffer.read}). *)

(** {1:loading Loading} *)

val check_shape : int array -> unit
(** [check_shape s] is [()] if a layout has the shape [s].

    Raises {!Fail.Malformed} naming [s] otherwise. *)

val alignment : ('v, 's) Nx_array.Dtype.t -> int
(** [alignment dt] is the alignment of [dt]'s elements in bytes. *)

val mapped : Rig.Buffer.t -> int -> Rig.Buffer.t option
(** [mapped b k] is [Some h], [h] the host's borrow of [b]
    ({!Rig.Buffer.borrow}), iff the host borrows [b] and [h] starts on a
    multiple of [k] bytes both in its memory ({!Rig.Buffer.offset}) and as an
    address ({!Rig.Buffer.aligned}), as {!Nx_array.v} requires of host memory.
    [k] is a power of two.

    Raises as {!Rig.Buffer.borrow} does. *)

val value :
  big:bool ->
  Rig.Buffer.t ->
  Nx_array.Dtype.any ->
  Nx_array.Layout.t ->
  Nx.host Nx.packed
(** [value ~big b dt l] is the host value of [dt] elements laid out by [l] over
    [b], bytes of a file or of host memory, big-endian iff [big]. Elements of
    the host's byte order are read where they lie if [mapped b (alignment dt)]
    is [Some h]: the value reads [h], [b]'s own memory, and its donation writes
    its result elsewhere ({!Nx.Repr.of_array}). Any others are read into memory
    that the value owns.

    Raises [Invalid_argument] as {!Nx_array.v} does. *)

val copied :
  big:bool ->
  Rig.Buffer.t ->
  Nx_array.Dtype.any ->
  Nx_array.Layout.t ->
  Nx.host Nx.packed
(** [copied ~big b dt l] is {!value} over a copy of [b]'s bytes in fresh host
    memory, which the value owns. *)

val owned :
  big:bool ->
  Rig.Buffer.t ->
  Nx_array.Dtype.any ->
  Nx_array.Layout.t ->
  Nx.host Nx.packed
(** [owned ~big b dt l] is {!value} over the host memory [b] itself, which the
    value owns from then on: its donation may write there
    ({!Nx.Repr.unsafe_of_array}), so nothing else may read or write [b] again.

    Raises [Invalid_argument] as {!Nx_array.v} does. *)

(** {1:saving Saving} *)

val with_bytes : by:string -> ('v, 's, 'd) Nx.t -> (bytes -> 'a) -> 'a
(** [with_bytes ~by x f] is [f b], [b] the bytes of [x]'s elements in C order,
    little-endian, read on the host for the extent of [f] ({!Nx.Repr.read},
    {!Nx_array.read}), which leaves [x]'s memory unshared. [x]'s dtype must be
    of a byte or more, and [f] must not keep [b].

    Raises [Invalid_argument] naming [by] if [x] is traced or dead, but for a
    dead [x] on a big-endian host, where the swap's nx operation raises first,
    naming itself. A failed check pending on [x] raises as {!Nx.Repr.read}
    raises it. *)
