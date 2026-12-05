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

val pages : Rig.Buffer.t -> first:int -> length:int -> Rig.Buffer.t
(** [pages file ~first ~length] is the [length] bytes of [file] from byte
    [first], on the host. They are the host's borrow of them, a file's pages
    mapped into the host, or a copy of those bytes alone where the host cannot
    borrow them, so a read of a range of such a file reads that range.

    Raises [Invalid_argument] as {!Rig.Buffer.view} does if the bytes do not
    lie in [file]. *)

val whole : Rig.Buffer.t -> Rig.Buffer.t
(** [whole file] is [pages file] of all its bytes. *)

val read : Rig.Buffer.t -> (bytes -> 'a) -> 'a
(** [read b f] is [f] of [b]'s bytes, [b] on the host ({!Rig.Buffer.read}). *)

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
  Rig.Buffer.t ->
  ('v, 's) Nx_array.Dtype.t ->
  Nx_array.Layout.t ->
  ('v, 's, Nx.host) Nx.t
(** [value b dt l] is the host value of [dt] elements laid out by [l] over [b],
    bytes of a file or of host memory, in the host's byte order. Where
    [mapped b (alignment dt)] is [Some h], the value reads [h], [b]'s own
    memory, and its donation writes its result elsewhere ({!Nx.Repr.of_array}).
    Otherwise it reads a copy of [b]'s bytes, which it owns
    ({!Nx.Repr.unsafe_of_array}).

    Raises [Invalid_argument] as {!Nx_array.v} does. *)

val copied :
  Rig.Buffer.t ->
  ('v, 's) Nx_array.Dtype.t ->
  Nx_array.Layout.t ->
  ('v, 's, Nx.host) Nx.t
(** [copied b dt l] is {!value} over a copy of [b]'s bytes in fresh host memory,
    which the value owns ({!Nx.Repr.unsafe_of_array}): for bytes nothing else
    may read once loaded, such as an inflated entry's.

    Raises [Invalid_argument] as {!Nx_array.v} does. *)

val byteswap : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t
(** [byteswap x] is [x] with the bytes of each element reversed, those of each
    component for a complex dtype. *)

val little :
  Rig.Buffer.t ->
  ('v, 's) Nx_array.Dtype.t ->
  Nx_array.Layout.t ->
  ('v, 's, Nx.host) Nx.t
(** [little b dt l] is {!value} of little-endian elements: swapped on a
    big-endian host. *)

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
