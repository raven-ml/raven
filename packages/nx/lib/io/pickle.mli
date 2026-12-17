(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Pickles decoded with their calls as data. [Nx_io.Pytorch] states the opcodes
    accepted.

    The decoded value is a graph of {e nodes}, each made by one opcode and
    numbered from 0. As in Python, the graph may be cyclic, and a node a call is
    given may gain items after the call. Nothing is ever called. Decoding takes
    time and memory linear in the pickle's length, and recurses nowhere. *)

type value =
  | Null
  | Bool of bool
  | Int of int
  | Long of string
      (** Outside [int]'s range: its two's complement, little-endian, in the
          fewest bytes. *)
  | Float of float
  | String of string
  | Bytes of string
  | Global of string
      (** A global's dotted name, Python 2's [__builtin__] and [copy_reg] read
          as [builtins] and [copyreg] below protocol 3, as Python 3 reads them.
      *)
  | Node of node

and node = private {
  id : int;
  at : int;  (** The byte of the opcode that made the node. *)
  kind : kind;
  mutable changed : int;  (** The byte of the last opcode that added to it. *)
}

(** The kinds of nodes. A dict's entries keep their order, and a key given twice
    is twice. *)
and kind =
  | Tuple of value array
  | List of value Dynarray.t
  | Set of value Dynarray.t
  | Dict of (value * value) Dynarray.t
  | Bytearray of string
  | Persistent of int  (** The persistent id of this index in [ids]. *)
  | Call of call
  | New of { class_ : value; mutable states : (int * value) list }
      (** An object [NEWOBJ] or [NEWOBJ_EX] makes of a class, and what each
          [BUILD] gives it, the last first, each with its byte. *)

and call = private {
  fn : value;
  args : value array;
  items : value Dynarray.t;
  entries : (value * value) Dynarray.t;
  mutable built : bool;  (** Whether [BUILD] gives the result a state. *)
}
(** The type for calls: [fn] applied to [args], then [items] and [entries] added
    to the result. *)

type decoded = {
  value : value;
  stop : int;  (** The position after the pickle's [STOP]. *)
  nodes : int;  (** The number of nodes. *)
  ids : (int * value) array;  (** The persistent ids, each with its byte. *)
}

val decode : Storage.bytes -> pos:int -> decoded
(** [decode b ~pos] is the pickle at [pos] in [b]. The [Dynarray]s of its nodes
    must not be changed.

    Raises {!Fail.Malformed} naming the byte, counted from [pos], if the pickle
    is malformed or uses an opcode [Nx_io.Pytorch] refuses. *)
