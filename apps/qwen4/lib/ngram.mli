(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The rows of Qwen4's n-gram table that each token reads.

    Qwen4's n-gram layer ({!Ple}) reads, for each token, rows of a large
    {e table} that hashes of the n-grams ending at the token select (sizes from
    {!Config.t}). The {e n-gram of [k] tokens} of a token, for [k] from [2] to
    [ngram], is [w0 … w(k-1)]: [w0] is the token, and [wj] the token [j] before
    it in its sequence, or [eos] where the sequence starts after that token or
    where [wi] is [eos] for an [i] from [1] to [j - 1]. So an n-gram reaches
    back to an eos and no further. Its {e mix} is
    [w0 m0 ^ w1 m1 ^ … ^ w(k-1) m(k-1)], int64 products joined by exclusive or,
    where [m] are the table's {e multipliers}.

    The table's {e heads} are [ngram_heads] for each length of n-gram, the
    shortest first. Head [h] is a run of [size h] rows from row [offset h], and
    gives a token the row [offset h + mix mod size h] of the n-gram of its
    length. A token reads one row a head, each of [ple_dim / heads] values,
    [heads] being [(ngram - 1) * ngram_heads]. A multiplier is at most
    [max_int64 / (vocab - 1)] and [eos] lies in [\[0, vocab)], so that each
    product of a token in [\[0, vocab)] and each mix lie in [[0, max_int64]]:
    there a floored, a truncated and an unsigned remainder are one number. A
    token is hashed as the caller gives it; an image's tokens are its
    placeholder id.

    The table stays on the host, as its {e shards} hold it: consecutive runs of
    its rows, each a float array of any float dtype or a packed matrix
    ([Nx_quant.matrix]), as mapped from a file. {!rows} reads each shard that
    holds an id once, for its own ids alone, decoding only those rows, and joins
    the rows read in their ids' order: its work grows with the ids and the
    shards they fall in, never with the table's other shards, and it copies no
    shard. A caller places the rows where the model computes.

    {b Positions.} A token's position is the cache index's
    ({!Kaun.Cache_index.positions}). A token at position [0] starts its
    sequence: the tokens before it are [eos]. The tokens before a call's first
    are a {e state} kept for each sequence, its last [ngram - 1] tokens
    ({!Kaun.Cache_index.recent}), so a lane's tokens must follow its padding at
    consecutive positions. A token at a negative position is padding: it changes
    neither the state nor another token's rows. *)

type t
(** The type for the n-gram hash of a model and its table. *)

val make :
  Config.t ->
  multipliers:int64 array ->
  sizes:int64 array ->
  offsets:int64 array ->
  (float, 'b, Nx.host) Nx.t list ->
  t
(** [make cfg ~multipliers ~sizes ~offsets shards] is the hash of [cfg]'s sizes
    over the table of [shards], each [[| rows_i; ple_dim / heads |]], their rows
    in order the table's [rows]: [multipliers.(j)] multiplies [wj], and
    [sizes.(h)] and [offsets.(h)] are head [h]'s. The shards are held as given.

    Raises [Invalid_argument] if [eos] is outside [\[0, vocab)], [multipliers]
    does not hold [ngram] values in [[0, max_int64 / (vocab - 1)]], [sizes] or
    [offsets] does not hold [heads] values, a size is not positive, an offset is
    negative, an offset plus its size passes [rows], [shards] is empty, or a
    shard has another shape. *)

val state :
  Config.t ->
  ('r, Nx.host) Kaun.Cache_index.room ->
  (Nx.host Nx.int64_t, [ `Sequence ]) Kaun.Cache_index.pool
(** [state cfg room] is a state of zeros made through [room]: each sequence's
    last [ngram - 1] tokens, [[| slots; ngram - 1 |]]. *)

val ids :
  t ->
  (Nx.host Nx.int64_t, [ `Sequence ]) Kaun.Cache_index.pool ->
  Nx.host Kaun.Cache_index.t ->
  Nx.host Nx.int64_t ->
  Nx.host Nx.int64_t * (Nx.host Nx.int64_t, [ `Sequence ]) Kaun.Cache_index.pool
(** [ids g st index tokens] is [(ids, st')]: the table's row each head gives
    each of the [tokens], [[| batch; seq |]], which [index] places, read through
    [st], as [[| batch; seq; heads |]]; and the state after them.

    Raises [Invalid_argument] as {!Kaun.Cache_index.recent} does. *)

val rows :
  t -> (float, 'b) Nx.dtype -> Nx.host Nx.int64_t -> (float, 'b, Nx.host) Nx.t
(** [rows g dt ids] is the table's rows at [ids], [[| …; heads |]], in
    [\[0, rows)], a token's rows side by side in head order, [[| …; ple_dim |]]:
    each value as its shard holds it, bit for bit, cast to [dt] ({!Nx.cast}). It
    reads [ids] on the host ({!Nx.to_array}). *)
