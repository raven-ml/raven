(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What a model's layers keep between calls, and where a call's tokens sit.

    A model keeps {e state} between calls: records of {e pools}. A pool is a
    tensor whose axis 0 counts its {e slots}, and a {e store}, which says how
    its entries are addressed. A {e room} gives the slots of each store and
    where each tensor lies; a model makes its state through one.

    A call holds [batch] {e lanes} of [seq] tokens. A token's {e position} is
    its place in its sequence, [0] the first, [-1] padding. An {e index} says
    where the call's tokens sit; a model reads only its {!positions}, and the
    functions of {!section-reading} read the rest by each pool's store. A
    store's {e table} has a row per sequence and a {e column} per position, per
    block, or one for the [Sequence] store; a {e cell} names the slot holding
    its column's entry. An index's {e width} is the columns a lane may read; a
    lane's {e length} is one past its last position in the call. A {e tree} is a
    call whose tokens are branches of guesses.

    A runner makes a {!room}, the model's state through it, and learns the
    stores and bytes it holds from {!stores}. Each call it makes an index
    ({!lanes}, {!make}, {!whole}, {!packed}), calls the model, and keeps the
    state returned and {!make}'s tables. One sequence, token by token:

    {[
    let room = Cache_index.room at (Lanes { batch = 1; length = 4096 })
    let step st pos ids = Model.cached cfg p st (Cache_index.lanes room pos) ids
    ]}

    {1:laws Laws}

    + {b Column is position, or the sequence.} A cell names the slot holding
      position or block [j], each slot once a row, or for the [Sequence] store
      the state after the sequence's last token. Two rows share a slot only
      after the same tokens.
    + {b [-1] addresses nothing.} A position, slot, cell or row of [-1], or
      outside its tensor, writes nothing and reads zero, as {!Nx.scatter} and
      {!Nx.take} do, eagerly and compiled alike.
    + {b A token writes at its own slot,} the one the call names, and its cell
      names it; in blocks only a token that closes its block, and a lane with a
      token its [Sequence] state after its last token. Padding writes nothing.
    + {b Write targets are distinct.} No two tokens or lanes write one slot, and
      none a slot another row's cell names. Two lanes with tokens must not name
      one row beside a store in blocks or the [Sequence] store. Broken, a target
      holds an unspecified one of the writes, element by element; every other is
      exact.
    + {b An unread column contributes zero,} whatever its slot holds: one at or
      past the lane's length, below its store's reach for every token of the
      lane, or one a token does not see. Its slot is not read.
    + {b A store is a constant.} Its pool's walk reports it, so each store
      compiles its own program. Positions, slots and tables are inputs.
    + {b A [Sequence] state is read before the call and written after it,}
      respectively at the slot its cell named before the call and at the slot
      the call names. A lane's first position must be [0] or one past the last
      position of the state it reads; nothing checks it. Nothing is read at or
      after a token at position [0]. *)

(** {1:declaring Declaring} *)

(** The type for stores. Equal stores share slots and a table. *)
type _ store =
  | Positions : {
      reach : int option;
      every : int;
      context : int;
    }
      -> [ `Positions ] store
      (** An entry per block of [every] positions below [context], in
          [ceil (context / every)] columns. A token reads the entries at the
          [reach] positions ending at its own, all up to its own with [None]. *)
  | Sequence : [ `Sequence ] store  (** One entry per sequence, its state. *)

type any_store =
  | Any : _ store -> any_store
      (** The type for a store of either kind, as a runner holds them. *)

type ('a, 'k) pool = { store : 'k store; entries : 'a }
(** The type for pools: [entries], [[| slots; entry… |]], and their store. *)

val walk_pool :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'k) pool -> ('b, 'k) pool
(** [walk_pool c p] reports at [c]'s path the case ["Cache_index.Positions"] and
    its fields, or ["Cache_index.Sequence"], then walks [p.entries] as a leaf at
    ["entries"]. *)

type ('r, 'd) room
(** The type for rooms: the slots a state is made with, and where its tensors
    lie on ['d], by roles ['r] the model names. *)

(** The type for the slots of a room's stores. *)
type size =
  | Lanes of { batch : int; length : int }
      (** [batch * ceil (length / every)] slots a [Positions] store, [batch] the
          [Sequence] store. *)
  | Counts of (any_store -> int)  (** [counts s] slots for store [s]. *)

val room :
  ?cut:('r -> axis:int -> 'd Nx.Placement.t) ->
  'd Nx.Placement.t ->
  size ->
  ('r, 'd) room
(** [room ~cut at size] makes tensors of [size] at [at], or at [cut role ~axis]
    for a tensor that declares the cut [(role, axis)], [axis] counted in the
    whole tensor as an importer counts a leaf's.

    Raises [Invalid_argument] if a size of [Lanes] is negative. {!pool} raises
    on a negative count. *)

val pool :
  ?cut:'r * int ->
  ('r, 'd) room ->
  ('v, 's) Nx.dtype ->
  'k store ->
  int array ->
  (('v, 's, 'd) Nx.t, 'k) pool
(** [pool ~cut room dt store entry] is a pool of zeros of [dt],
    [[| slots; entry… |]], [slots] the room's for [store], cut by [cut].

    Raises [Invalid_argument] if a field of a [Positions] store is not positive,
    [cut]'s axis is [0] or not an axis of the pool, or the room's count for
    [store] is negative. *)

val stores : ('s, 'd) Nx.Ptree.t -> 's -> (any_store * int) list
(** [stores s x] is each store of [x]'s pools, in the walk order of its first
    array, with the bytes one slot of it takes: the sum, over its arrays, of one
    entry's bytes on the device holding most of that array. An array's store is
    read from what [s]'s walk reports ({!Nx.Ptree.visits}), its bytes from its
    dtype and each device's window of it. It reads no element: a runner learns a
    model's stores and bytes from a state of no slots made in its room, and
    gives each store its slots.

    Raises [Invalid_argument] naming the path of an array no pool's walk
    reaches. *)

(** {1:indices Indices} *)

type 'd t
(** The type for cache indices of [batch] lanes of [seq] tokens on ['d]. *)

val lanes : ('r, 'e) room -> 'd Nx.int64_t -> 'd t
(** [lanes room pos] is the index of tokens at [pos], [[| batch; seq |]], in a
    room of [Lanes { batch; length }], lane [b] sequence [b]: column [j] of a
    [Positions] store of [w = ceil (length / every)] columns is slot
    [b * w + j], the [Sequence] state slot [b], read and written in place. A
    lane must hold one run of consecutive positions after its padding. A lane
    with [Sequence] state that rewinds reads its later state; a runner that
    rejects tokens uses {!make} and a spare slot. A function of
    {!section-reading} raises [Invalid_argument] if a pool's slots are not the
    room's.

    Raises [Invalid_argument] if [room] is not of [Lanes], [pos]'s batch is not
    its [batch] or [seq] is [0]; at a wait ({!Nx.check}) if a position is at or
    past [length]. *)

val make :
  ?row:'d Nx.int64_t ->
  ?sees:'d Nx.bool_t ->
  pos:'d Nx.int64_t ->
  (any_store * 'd Nx.int64_t * 'd Nx.int64_t) list ->
  'd t * 'd Nx.int64_t list
(** [make ~pos stores] is [(index, tables)] for tokens at [pos],
    [[| batch; seq |]], and per store [(store, table, slots)]: [table],
    [[| rows; width |]], at most the store's columns wide, and [slots], the slot
    each token writes, [[| batch; seq |]], read in blocks only at a token that
    closes its block, or each lane's state, [[| batch; 1 |]]. Lane [b] reads
    table row [row.(b)] (default [b]); lanes of one row see each other's tokens
    as in one lane. [tables] are those given with each written slot named in its
    cell, a [Sequence] cell after the lane's read; a lane of padding names none.
    The addresses are computed here, once.

    With [sees], [[| batch; seq; seq |]], the call is a tree: token [i] reads
    the table's columns before the lane's least position and the tokens [j]
    where [sees.(b).(i).(j)] holds, and [tables] are those given. A store in
    blocks, the [Sequence] store and {!Attention.Cache.attend}'s [only] raise in
    a tree.

    Raises [Invalid_argument] if a shape differs, a field of a [Positions] store
    is not positive, a store appears twice, or a table is wider than its store's
    columns; at a wait ({!Nx.check}) if a token's column is at or past its
    table's width, or two lanes with tokens name one row beside a store in
    blocks or the [Sequence] store. *)

val whole : ('v, 's, 'd) Nx.t -> 'd t * ('r, 'd) room
(** [whole x] is the index of whole sequences, one a lane, for [x],
    [[| batch; seq; … |]], positions [0] to [seq - 1], and a room of no slots,
    both beside [x] ({!Nx.beside}). A token reads the call's tokens; a
    [Sequence] state reads as zero.

    Raises [Invalid_argument] if [x] has fewer than two axes or an empty [batch]
    or [seq]. *)

val packed : 'd Nx.int64_t -> 'd t * ('r, 'd) room
(** [packed pos] is {!whole} for lanes holding sequences one after another:
    token [i] reads the tokens [j <= i] with [j - pos.(j) = i - pos.(i)].
    {!recent}, {!extend} for a store in blocks, and {!Attention.Cache.attend}'s
    [only] raise on it.

    Raises [Invalid_argument] if [pos] does not have shape [[| batch; seq |]]
    with neither empty. *)

val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd t -> 'e t
(** [walk c index] walks [index], described by [Nx.Ptree.v walk]. It reports its
    constructor; for {!lanes} the room's [batch] and [length]; for {!make} each
    store in the order given, and whether [row] and [sees] are given. Its leaves
    are the positions and {!make}'s addresses. Two indices share a program only
    if their reports agree. *)

(** {1:reading For a model's layers}

    {!extend} takes a [Positions] pool, and {!recent}, {!read} and {!write} a
    [Sequence] pool. Each raises [Invalid_argument] on a pool whose store an
    index from {!make} lacks, and {!recent}, {!read} and {!write} raise in a
    tree. Each is differentiable through Rune in its tensors. *)

val positions : 'd t -> 'd Nx.int64_t
(** [positions index], [[| batch; seq |]], is each token's position, [-1] at
    padding. *)

val extend :
  'd t ->
  (('v, 's, 'd) Nx.t, [ `Positions ]) pool ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t * 'd Nx.bool_t * (('v, 's, 'd) Nx.t, [ `Positions ]) pool
(** [extend index p values] is [(seen, sees, p')]. [values],
    [[| batch; seq; entry… |]], holds an entry per token, written in [p'].
    [seen], [[| batch; width; entry… |]], is each lane's columns, the call's
    writes included; in a tree, the table's columns then the call's tokens; on a
    whole index the lane's own entries, a closing token's in blocks. [sees],
    [[| batch; seq; width |]], holds where a token sees a column: its
    sequence's, at or before its position, within the store's reach, a block
    once closed. No slot at or past a lane's length is read.

    Raises [Invalid_argument] if [values] has another shape, a field of the
    pool's store is not positive, or for a store in blocks in a tree or on a
    packed index. *)

val recent :
  'd t ->
  (('v, 's, 'd) Nx.t, [ `Sequence ]) pool ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t * (('v, 's, 'd) Nx.t, [ `Sequence ]) pool
(** [recent index tail values] is [(seen, tail')] for a layer whose tokens read
    the [r] values before them in their sequence, as a causal convolution does.
    [tail], [[| slots; r; … |]], holds each sequence's last [r] values;
    [values], [[| batch; seq; … |]], one value per token. [seen],
    [[| batch; r + seq; … |]], holds each lane's tokens in its last columns and,
    in the [r] columns before them, the values at the [r] positions before its
    first token, as {!read} gives them. It is zero before position [0], in the
    columns before that history, and throughout a lane of padding. [tail'] holds
    each lane's last [r] values, history and tokens together, as {!write} writes
    them. {!Conv.apply} over [seen], without padding and with a filter that
    spans [r + 1] positions, gives each token the causal convolution of its
    whole sequence.

    Raises [Invalid_argument] if a shape differs or on a {!packed} index; except
    on a whole index, at a wait ({!Nx.check}) if a lane's positions are not one
    run after its padding. *)

val read : 'd t -> (('v, 's, 'd) Nx.t, [ `Sequence ]) pool -> ('v, 's, 'd) Nx.t
(** [read index p] is each lane's state, [[| batch; entry… |]], at the slot its
    cell named before the call; zero for padding and for a lane whose first
    position is [0]; zeros by broadcast on a whole or packed index. A layer that
    reads a state must {!write} the next one: a state read and not written stays
    as it was. *)

val write :
  'd t ->
  (('v, 's, 'd) Nx.t, [ `Sequence ]) pool ->
  ('v, 's, 'd) Nx.t ->
  (('v, 's, 'd) Nx.t, [ `Sequence ]) pool
(** [write index p u] is [p] with each lane's state of [u],
    [[| batch; entry… |]], at the slot the call names; a lane of padding writes
    nothing. On a whole or packed index it is [p].

    Raises [Invalid_argument] if [u] has another shape. *)

(**/**)

(* For {!Attention.Cache}. *)

val walk_store : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'k store -> 'k store
(** [walk_store c s] reports [s] at [c]'s path as {!walk_pool} does, for a
    record whose arrays below that path all hold entries of [s], as
    {!Attention.Cache.walk} walks one. {!stores} gives each array the store last
    reported on its path. *)

type 'd view
(** The type for an index as a layer over a pool of one [Positions] store reads
    it. *)

val view :
  fn:string ->
  ?only:'d Nx.int64_t ->
  slots:int ->
  [ `Positions ] store ->
  'd t ->
  'd view
(** [view ~fn ~only ~slots store index] is [index] as a layer over a pool of
    [store] of [slots] slots reads it, with [only] the positions each token
    reads, [[| batch; seq; n |]], [-1] for none. A cell outside the pool names
    no slot, as [-1].

    Raises [Invalid_argument], naming [fn], if a field of [store] is not
    positive, the index lacks the store, its width passes the store's columns,
    or [only] does not have that shape or is given in a tree or on a packed
    index; as {!extend} raises for a store in blocks. *)

val pages : 'd view -> 'd Nx.int64_t option
(** [pages v] is [Some p] for a view without [only] of an index with slots: [p],
    [[| batch; width |]], holds at [p.(b).(j)] the slot lane [b] reads at column
    [j], [-1] at a column it does not read. In a tree its last [seq] columns are
    the slots the call's tokens write. It is [None] on a whole or packed index
    and with [only]. *)

val lengths : 'd view -> 'd Nx.int64_t option
(** [lengths v] is [Some l] where {!pages} is, outside a tree: [l.(b)], the
    columns that stand at or before lane [b]'s last position. *)

val visible : 'd view -> 'd Nx.pair -> 'd Nx.bool_t
(** [visible v] is the [sees] of {!extend}, or with [only] of each token's
    chosen columns, as the mask of {!Nx.val-attention} over
    [[| batch; heads; seq; width |]]. Through {!pages} it shows a column whose
    cell is [-1], which {!pages} hides. *)

val put : 'd view -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t
(** [put v values pool] is [pool] with [values] written as {!extend} writes
    them.

    Raises [Invalid_argument] as {!extend} does. *)

val gather :
  'd view ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t * ('v, 's, 'd) Nx.t
(** [gather v values pool] is {!extend}'s [seen] and pool; with [only] [seen] is
    each token's chosen columns, [[| batch; seq; n; entry… |]], zero where the
    token does not see one.

    Raises [Invalid_argument] as {!extend} does. *)

(**/**)
