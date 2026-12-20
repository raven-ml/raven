(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** {!Nx.attention}'s derivative, as its construct's default computes it.

    At a call's operands and its [o] and [lse], the derivative is linear in the
    tangents of the query, keys, values and the pair program's float loads, and
    its transpose maps cotangents of [o] and [lse] back to them. A pair's weight
    is [p = exp (x - lse)], [0] where hidden; [κ] is [1] where the program's
    output 2 keeps a pair, [0] where it drops one; [ẋ] is the pair program's
    tangent. Along tangents, [l̇se = Σ p ẋ] and
    [ȯ = Σ κ p ẋ v - l̇se o + Σ κ p v̇]. Transposed, [δ = ō·o - l̄se] and each
    pair's score receives [p (κ ō·v - δ)], which the program's transpose reads
    back to the scaled score and each load, and each value [Σ κ p ō]. A row of
    no visible pair has zero weights and zero cotangents. *)

type spec = {
  prog : Nx_kernel.Prog.t;  (** The call's pair program. *)
  scale : float;
  paged : bool;  (** Whether the keys and values are pools read by a table. *)
  rows : bool;  (** Whether rows read the table. *)
  lengths : bool;  (** Whether the call has lengths. *)
  starts : bool;  (** Whether the call has starts. *)
  tracked : bool array;
      (** For the query, the keys and the values, whether each has a tangent.
          One that has none is left out of the tangents and the cotangents. *)
  tangents : bool array;
      (** For each load, whether it has a tangent: a float load. *)
}
(** The type for what a derivative knows of its call beside its values. *)

val score_transpose : spec -> Nx_kernel.Prog.t option
(** [score_transpose spec] is the program reading a pair's score cotangent
    [s̄] back to its scaled score, over the pair program's operands then
    [s̄], or [None] where the program's score does not read the scaled
    score. *)

type blocks
(** The type for the blocks of query rows {!forward} computes apart. *)

val blocks : 'r Nx.Prim.t -> blocks
(** [blocks op] is the blocks of the [Attention] [op]'s query rows, each to be
    computed against the keys its rows may see, read from [op]'s program, its
    shapes and its dtypes alone, by eager {!Nx.Prim.eval} on arrays of its
    own: a dense call of at least 128 query rows whose program hides some
    keys from some rows by their positions, as a causal mask does, splits
    its rows into blocks of at least 64, at most 8 of them; another call is
    one block.

    Raises [Invalid_argument] if [op] is not an [Attention]. *)

val forward : blocks -> 'r Nx.Prim.t -> 'r
(** [forward b op] is the [o] and [lse] of the [Attention] [op], of a row, a
    key and a key head, in the blocks [b] of [blocks op], each as
    contractions and maps of its pair loop, by {!Nx.Prim.eval}: [lse = m +
    log Σ exp (x - m)] over the seen pairs, [m] their greatest score, [-∞]
    where none is seen, and [o = Σ κ p v]. Its bits are not nx's.

    Raises [Invalid_argument] if [op] is not an [Attention]. *)

val linear :
  spec -> transposed:bool -> read:bool -> 'd Nx.Prim.any array ->
  'd Nx.Prim.any array -> 'd Nx.Prim.any array
(** [linear spec ~transposed ~read data args] is the derivative at [data] — the
    query, keys and values, the table, its rows, the lengths and the starts
    where [spec] has them, the loads, then [o] and [lse] — applied to [args]:
    the tangents of each of the query, keys and values [spec.tracked] marks and
    of each load [spec.tangents] marks, giving [ȯ] and [l̇se]; where
    [transposed], cotangents of [o] and [lse], giving those operands'. Keys' and
    values' are the pools' where paged. It computes as contractions and maps of
    the pair loop, by {!Nx.Prim.eval}.

    Where [read], the lengths are not traced, the operands lie on one device and
    the pair program reads no lead coordinate, it reads the lengths on the host,
    a wait on their set, and computes each lead index over its keys before its
    length rounded up to a power of two and to whole pages, in groups of lead
    indices of one such count: a row of [n] keys over at most [max (2n) page]
    keys, [page] [1] for dense keys, in at most [⌈log₂ tk⌉ + 2] groups. Starts
    do not shorten a group. Otherwise it computes the whole pair loop. A caller
    under a tracer that stages its operations passes [read = false], since the
    program it records must not depend on the lengths' values.

    Raises [Invalid_argument] if [data] or [args] are not of these dtypes
    and devices. *)
