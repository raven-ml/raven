(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What a model's layers keep between calls, and where a call's tokens sit.

    A model keeps {e state} between calls: records of {e pools}. A pool of
    [slots] slots is one tensor of [slots] rows whose axis 0 is the slot axis,
    with no batch axis: slot [s] is row [s] of every pool. A pool's {e store}
    says how its entries are addressed: one per position or block of positions
    ([Positions]), or one per sequence ([Sequence]). A {e room} gives the slots
    of each store and where each tensor lies; a model makes its state through
    one ({!section-declaring}), and a runner learns the stores and bytes it
    holds from {!leaves}.

    A cache index says, for one call, which position each token holds and which
    slots hold the positions of its sequence. A room's {e lanes} ({!lanes}), one
    contiguous run of slots per sequence ({!rows}), paged allocation, a prefix
    shared by two sequences, a forked beam, a tree of draft tokens verified in
    one call ({!draft}) and several sequences packed in one lane ({!packed}) are
    all values of an index, and a layer is the same for each. A model passes the
    index it was given to every layer and never looks inside; a layer calls
    {!extend} on each of its pools and attends under {!visible}, or weighs them
    under {!mask}, or stores with {!store} and reads its pools in place through
    {!pages}. A layer that keeps one entry per block of positions reads its
    pools through {!val-every}, and one that attends to a few columns per token
    through {!select}. A layer whose tokens read the few values before them in
    their lane, as a causal convolution does, keeps those in a ring ({!recent}),
    and one that keeps a state per sequence reads and writes it with {!read} and
    {!write}. {!walk} is an index's structure, which a compiled step's signature
    names.

    One sequence, token by token, in a room of one lane:

    {[
    let room = Cache_index.room at (Lanes { batch = 1; length = 4096 })
    let step st pos ids = Model.cached cfg p st (Cache_index.lanes room pos) ids
    ]}

    For a reader coming from serving systems: the table is a block table whose
    blocks hold one position each, and the slot a token stores at, the one its
    table names at its position, is what those systems call its slot mapping.

    {1:laws Laws}

    + {b Column is position.} Column [j] of a sequence's row of the table is the
      slot holding position [j], and column [j] of a table of blocks of [m]
      positions ({!val-every}) the slot holding block [j], positions [j * m] to
      [j * m + m - 1]. A column {e stands at} its position, or at its block's
      last. Under a {!draft} the columns are the table's, then the call's
      tokens, each standing at its token's position. Within a row a slot appears
      once. What a layer stores may depend on the position and on every token
      before it (a rotated key above the first block), so two sequences share a
      slot only at the same column, after the same tokens. Every column a token
      sees names a slot that this call or an earlier one stored. A {e hole} is
      a column inside that range that is unallocated. {!mask} hides it,
      {!extend} reads zero there and {!pages} holds [-1]. {!visible} reads no
      table and shows it, so an attention under {!visible} hides a hole only
      through {!pages}. A column that names a
      slot outside the pool reads as zero in {!extend}'s [seen] and addresses
      nothing through {!pages}; {!mask}, which reads no pool, shows it. A
      column is freed and becomes [-1] once it is below every reach still to
      be fed. A layer's reach through a table is the furthest back any of its
      reads looks: its window, its selections, and a closing token's read of
      its block's positions.
    + {b [-1] addresses nothing.} A position of [-1] is padding, a table entry
      of [-1] is an unallocated column, and a lane whose [row] is [-1] is
      padding throughout; every negative number reads as [-1] does. A slot
      outside the pool and a row outside the table address nothing either. A
      store at a slot that addresses nothing is dropped and a read of one is
      zero, as {!Nx.scatter} and {!Nx.take} do at an index outside a tensor, so
      an eager run and a compiled run agree on every cache index.
    + {b A token stores at its own column:} the slot its table names at the
      column that stands at its position, or under a {!draft} the slot the draft
      names. In blocks of [m] positions only a block's last token has one; the
      others store nothing. Outside a draft, a token whose position is past the
      last column stores nothing.
    + {b Write targets are distinct.} Within a call the targets that address a
      slot are distinct, and a slot another sequence's table names is never one
      of them: a shared slot is one an earlier call wrote. Two tokens aimed at
      one slot leave it holding, element by element, an unspecified one of their
      stores, and an eager and a compiled run may differ there; every other slot
      is exact. These are obligations on the table alone.
    + {b Padding stores nothing.}
    + {b A column [-1] in {!pages} is never read,} whatever its slot holds:
      one that is unallocated, that stands past every position of the lane
      (under a {!draft}, a table column at or past the lane's least
      position), or that stands below the index's {!window} for every token
      of the lane. {!extend} reads zero there before any weight multiplies it,
      and an attention through {!pages} reads no key there. Under a {!draft},
      the column of a token that stores nothing addresses nothing either.
      {!pages} and the {!mask} read one window, the index's, so a layer cannot
      hide with one and mask with another. Under a selection ({!select}) this
      holds per chosen column, and a column the token did not choose is not
      read.
    + {b Values vary, shapes do not.} Positions, tables, the tables of blocks
      included, and the size of a {!window} are tensors: under [Rune.jit] they
      are inputs of the step, and one compiled program serves every position,
      every allocation and every window's size.
    + {b A position is a token's place in its sequence:} [-1] is padding and [0]
      the first token, and {!positions} gives each token's. A function that
      keeps a summary of each lane between calls, as {!recent} keeps a ring and
      a recurrent layer its state, reads none of it at or after a token at [0],
      and returns it unchanged for a lane of padding.
    + {b A [Sequence] state is read before the call and written after it,} both
      at the lane's slot. A lane's first position must be [0] or one past the
      last position of the state it reads; nothing checks it. Nothing is read at
      or after a token at position [0]. *)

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

type leaf = { store : any_store; bytes : int }
(** The type for one array of a state: its pool's store, and the bytes one entry
    takes on the device holding most of it. *)

val leaves : ('s, 'd) Nx.Ptree.t -> 's -> leaf list
(** [leaves s x] is each array of [x] in walk order, its store read from what
    [s]'s walk reports ({!Nx.Ptree.visits}), its bytes from its dtype and each
    device's window of it. It reads no element: a runner learns a model's stores
    and bytes from a state of no slots made in its room.

    Raises [Invalid_argument] naming the path of an array no pool's walk
    reaches. *)

(** {1:indices Indices} *)

type 'd t
(** The type for cache indices of [batch] lanes of [seq] tokens each, on the set
    ['d]. *)

(** {1:constructors Constructors} *)

val make :
  ?row:'d Nx.int64_t ->
  ?every:(int * 'd Nx.int64_t) list ->
  pos:'d Nx.int64_t ->
  table:'d Nx.int64_t ->
  unit ->
  'd t
(** [make ~pos ~table ()] is the index of tokens at positions [pos] in sequences
    held at the slots [table], with:

    - [pos], of shape [[| batch; seq |]]: [pos.(b).(i)] is the position of token
      [i] of lane [b] in its sequence, [-1] for padding.
    - [table], of shape [[| rows; context |]]: [table.(r).(j)] is the slot
      holding position [j] of sequence [r], [-1] when none is allocated.
    - [row], of shape [[| batch |]]: the sequence of each lane, [-1] for a lane
      of padding. Without it lane [b] is sequence [b] and [rows] must equal
      [batch]. Several lanes may name one sequence: its tokens, one per lane,
      see each other as they would in one lane.
    - [every], for a layer that keeps one entry per block of [m] positions
      ({!val-every}): pairs [(m, blocks)], one per [m], where [blocks], of shape
      [[| rows; context_m |]], names at [blocks.(r).(j)] the slot holding block
      [j] of sequence [r], positions [j * m] to [j * m + m - 1], [-1] when none
      is allocated. Its slots are those of the pools read in blocks of [m].

    A token whose position is past the last column of the table it stores
    through stores nothing. One at [context] or more sees every column without
    itself, its output is unspecified, and an engine retires the sequence first.

    Raises [Invalid_argument] if a shape is wrong, an axis is empty, an [m] is
    below [2] or two pairs have one [m]. *)

val rows : ?every:int list -> context:int -> int array -> Nx.host t
(** [rows ~context lens] gives sequence [b] its own run of [context] slots,
    [b * context] to [b * context + context - 1], and places its [lens.(b)]
    tokens at positions [0] to [lens.(b) - 1]. Lanes are padded on the left to
    the longest, so [seq] is the largest length and the last column is every
    lane's last token; pad the token ids the same way. The matching pools have
    [Array.length lens * context] slots. For each [m] of [every], sequence [b]
    also owns the run of [c = (context + m - 1) / m] block slots from [b * c],
    and the pools read in blocks of [m] have [Array.length lens * c] slots. The
    last block of a run is closed only past the context when [m] does not divide
    it.

    Raises [Invalid_argument] if there is no lane, [context] is not positive, a
    length is negative or exceeds [context], or an [m] of [every] is below [2]
    or appears twice. *)

val lanes : ('r, 'e) room -> 'd Nx.int64_t -> 'd t
(** [lanes room pos] is the index of tokens at [pos], [[| batch; seq |]], in a
    room of [Lanes { batch; length }], lane [b] sequence [b]: column [j] of a
    [Positions] store of [w = ceil (length / every)] columns is slot
    [b * w + j], the [Sequence] state slot [b], read and written in place. A
    lane must hold one run of consecutive positions after its padding. A lane
    with [Sequence] state that rewinds reads its later state.

    It reads as the index of {!make} over a table naming those slots, a constant
    of the program: {!val-every}[ m] reads its blocks of [m] positions over
    [ceil (length / m)] columns. {!draft} refuses it, since every slot of the
    room is a lane's. {!extend}, {!store}, {!read} and {!write} raise
    [Invalid_argument] if a pool's slots are not the room's.

    Raises [Invalid_argument] if [room] is not of [Lanes], [pos]'s batch is not
    its [batch] or [seq] is [0]; at a wait ({!Nx.check}) if a position is at or
    past [length]. *)

val whole : ?lens:int array -> batch:int -> seq:int -> unit -> Nx.host t
(** [whole ~batch ~seq ()] is the index of whole sequences at positions [0] to
    [seq - 1]: nothing is read and nothing is kept, so a layer given it leaves
    its cache as it was. With [lens], lane [b] holds [lens.(b)] tokens padded on
    the left, as in {!rows}.

    Raises [Invalid_argument] if [batch] or [seq] is not positive or a length
    does not fit. *)

val packed : seq:int -> int array array -> Nx.host t
(** [packed ~seq lens] is the whole index of lanes that each hold several
    sequences one after another: lane [b] holds sequences of [lens.(b).(0)],
    [lens.(b).(1)], ... tokens, padded on the left to [seq] as in {!whole}, and
    each sequence's tokens are at positions [0] to [n - 1]. A token sees the
    tokens of its own sequence at or before its own and no other: under {!mask}
    token [j] of a lane is of token [i]'s sequence when [j - p_j = i - p_i],
    where [p] is the position. Nothing is read and nothing is kept.

    [packed ~seq (Array.map (fun n -> [| n |]) lens)] masks, extends and rotates
    as [whole ~lens ~batch ~seq ()]; packing several sequences in a lane gives
    each the outputs it has alone, up to floating-point reassociation. One
    compiled program serves every packing of [batch] lanes of [seq] tokens.

    Raises [Invalid_argument] if there is no lane, [seq] is not positive, a
    length is negative or a lane's lengths sum past [seq]. *)

val window : int -> 'd t -> 'd t
(** [window w index] is [index] whose tokens see only the last [w] positions at
    or before their own, themselves included. It replaces the window [index]
    had. A window wider than every position hides nothing: [window max_int
    index] masks, reads and attends to the bits [index] does.

    An index is built without a window. The size is a scalar tensor of the
    index, made beside its positions ({!Nx.beside}). A window made inside a
    traced function is a constant of that trace. {!Attention.Cache.attend} takes
    the window from its cache's store and refuses an index that has one. Steps
    windowed apart and then stacked along a new axis 0 map under [Rune.vmap],
    each under its own window; a window set on an index already stacked is a
    scalar with no axis to map, and [Rune.vmap] refuses that index as an
    argument.

    Raises [Invalid_argument] if [w] is not positive. *)

val select : 'd Nx.int64_t -> 'd t -> 'd t
(** [select columns index] is [index] whose token [i] of lane [b] reads only the
    columns [columns.(b).(i)], of shape [[| batch; seq; k |]]: {!extend}'s
    [seen] has shape [[| batch; seq; k; ... |]], entry [c] of a token holding
    the column it chose [c]-th, and {!mask} has shape [[| batch; seq; k |]].
    Both read the selection from the index, as they read its window. A chosen
    column the token does not see (after its position, below the window, outside
    the context) reads as zero and is masked, and so is a chosen hole. A
    column chosen twice is read twice. What is stored does not change. It
    keeps [index]'s window and replaces any selection [index] had. On a whole
    index a column is a token of the lane, as in {!mask}, or a block of the
    lane under {!val-every}.

    A layer that attends to a few columns per token, chosen from scores or fixed
    as the last [w] positions, reads [k] rows per token whatever the context,
    where {!extend} without a selection reads [context] per lane.

    Raises [Invalid_argument] if [columns] does not have that shape, [k] is [0]
    or [index] is a {!draft}. *)

val draft : slots:'d Nx.int64_t -> sees:'d Nx.bool_t -> 'd t -> 'd t
(** [draft ~slots ~sees index] is [index] whose tokens are a draft verified in
    one call, a tree of guesses for instance, with:

    - [slots], of shape [[| batch; seq |]]: [slots.(b).(i)] is the slot token
      [i] of lane [b] stores at, [-1] for none. The caller takes them from the
      slots no table names.
    - [sees], of shape [[| batch; seq; seq |]]: [sees.(b).(i).(j)] says whether
      token [i] of lane [b] sees token [j] of the same lane. For a tree it is
      [true] at the token's ancestors and the token itself.

    Under a draft the table holds each sequence up to the call, and the columns
    are the table's, then the call's tokens: {!context} is the table's width
    plus [seq], and {!extend}'s [seen] is the table read followed by the call's
    [values]. A token sees the table's columns that stand before its lane's
    least position, and token [j] when [sees] says so; of both, only those that
    stand at or before its position and, under the index's {!window}, within it.
    Draft tokens store nothing in the table's columns.

    After verification the caller keeps a path by naming, in the next call's
    table, the slot of each kept token at the column of its position:
    [table.(r).(p_j) <- slots.(b).(j)]; the other slots are free again, and
    nothing is copied. A draft of one chain of tokens is a chunk, which needs no
    draft: tokens at consecutive positions store at their own columns.

    It keeps [index]'s window and replaces any draft [index] had.

    Raises [Invalid_argument] if [slots] or [sees] does not have that shape, or
    if [index] is whole or of {!lanes}, reads blocks ({!val-every}) or selects
    columns. *)

val every : int -> 'd t -> 'd t
(** [every m index] is [index] read in blocks of [m] positions, for a layer that
    keeps one entry per block (a compressed key, a summary): column [j] is the
    slot the index's table of blocks of [m] positions names for block [j],
    positions [j * m] to [j * m + m - 1], and it stands at the block's last
    position. That one rule gives each function its meaning in blocks:

    - {!extend} stores the values of the tokens that close a block, at positions
      [j * m + m - 1], and of no other token.
    - A token at [t] sees block [j] once the block is closed, when
      [(j + 1) * m <= t + 1], and under a window [w] while also
      [j * m + m - 1 > t - w]: {!mask}, the zeroing of {!extend} and {!select}
      read that rule.
    - {!context} is the width of the table of blocks, and {!positions} are the
      tokens' positions, as on [index].

    A pool read in blocks of [m] belongs to that table: its slot axis counts the
    table's slots. An unfinished block is no state: what its entry is made of is
    stored per position, in a pool of the positions' table, and the token that
    closes the block reads it there, through {!select} to bound the read.

    On a whole index the columns are the lane's blocks by position,
    [(seq + m - 1) / m] of them, and [seen] holds the values of the tokens that
    close them; a block the lane does not close reads as zero.

    [every m index] is [index] when [index] already reads blocks of [m]
    positions, so [every 1] of a constructor's index is that index. It keeps
    [index]'s window.

    Raises [Invalid_argument] if [m] is not positive, or, when [index] does not
    read blocks of [m] already, if it reads blocks of another size, selects
    columns, is a {!draft} or {!packed}, or has a table and none for blocks of
    [m] positions. *)

val advance : 'd t -> 'd t
(** [advance index] is the index of the next token of every lane. It keeps
    [index]'s window and {!val-every} and drops its selection and its {!draft}:
    [seq] is [1] and the position is one past the lane's greatest. A lane of
    padding advances to position [0], and a lane whose [row] is outside the
    table stays padding. It is per lane: where two lanes name one sequence it is
    not the sequence's next position, and the caller sets positions itself.

    Raises [Invalid_argument] on a whole index; at a wait ({!Nx.check}) if a
    lane of {!lanes} advances to its room's length. *)

(** {1:tokens The call's tokens} *)

val batch : 'd t -> int
(** [batch index] is the number of lanes. *)

val seq : 'd t -> int
(** [seq index] is the number of tokens per lane. *)

val context : 'd t -> int
(** [context index] is the number of columns a sequence can hold, the width of
    what {!extend} returns: the table's on an index with one, plus [seq] under a
    {!draft}, and [seq] on a whole index. Under {!val-every} a column is a
    block: the width of the table of blocks, or [(seq + m - 1) / m] on a whole
    index. *)

val positions : 'd t -> 'd Nx.int64_t
(** [positions index], of shape [[| batch; seq |]], holds each token's position,
    for rotating and for indexing a table of position embeddings. A padded
    token, a token of a lane whose [row] is outside the table included, is at
    [-1]. Every other token is at the position it was given, one past the last
    column of the index's tables included. {!Rope.apply} and {!Embedding.apply}
    read zero at [-1] and at a position past their own tables. It does not
    depend on {!val-every}, a {!window} or a selection. *)

(** {1:pools Pools} *)

val extend :
  'd t ->
  ('a, 'b, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t * ('a, 'b, 'd) Nx.t
(** [extend index values pool] is [(seen, pool')], with [pool] of shape
    [[| slots; ... |]], of any dtype and width:

    - [pool'] is [pool] with [values], of shape [[| batch; seq; ... |]], stored
      where the call's tokens sit, at the column that stands at each one's
      position (under {!val-every}, only a block's last token has one): one
      {!Nx.scatter} over the tokens, written into [pool]'s memory where [pool]
      is donated ({!Nx.donate}) and the computation lends it ([Rune.jit] in a
      program on one device). Every slot the call does not target is as it was.
    - [seen], of shape [[| batch; context; ... |]], is what those tokens attend
      over, read from [pool']: column [j] is the slot holding position [j], or
      block [j] under {!val-every}, so the call's own stores are in it. A column
      that is unallocated, that stands past every position of its lane, or below
      the index's {!window} for every token of its lane, is zero. Under a
      selection it is each token's chosen columns, of shape
      [[| batch; seq; k; ... |]] (see {!select}). Under a {!draft} the draft's
      tokens store at its slots, and [seen] is the table's columns followed by
      the draft's slots, zero at a token that stores nothing.

    On a whole index [seen] is [values], the values of the tokens that close
    each block under {!val-every}, or the chosen ones under a selection, and
    [pool'] is [pool]. Which case applies depends on how [index] was built and
    on no tensor's value, so it holds under [Rune.jit].

    Costs are in the call's tokens and in [context], never in [slots], where
    the write takes [pool]'s memory as above, or [pool] is the carry of a
    [Rune] loop's step where [Rune]'s rules for loops let it: compiled, the
    write then stores the tokens' rows alone into a pool of 8 bits or more per
    element. Otherwise it copies the pool. Compiled, the slot numbers and the
    zeroing fuse into the gather: the read is one gated load per element. That
    holds while the slot numbers stay an unevaluated expression of the index's
    tensors; forcing them into storage, as {!Nx.copy} does, costs a buffer and a kernel
    per pool per layer.

    Raises [Invalid_argument] if [values] does not have that shape. *)

val resolve : 'd t -> 'd t
(** [resolve index] is [index] with its addressing computed: the slot each of
    the call's tokens stores at and, without a selection, its {!pages} and
    {!lengths}. {!store}, {!extend}, {!pages} and {!lengths} read these tensors
    and give what they give on [index]; so do the other functions, except
    {!walk}, which reports them. A model that compiles each layer as its own
    program resolves the index once per call and passes it to every layer, which
    then computes none of the addressing. Compiled, an attention under
    {!visible} through {!pages}, bounded by {!lengths}, of a resolved index
    launches the attention's kernels alone.

    The tensors are computed where the index lies, so an index on a set that
    computes under [Rune.jit] alone must be resolved under it. {!window},
    {!select}, {!draft}, {!advance} and {!val-every} to another block size
    return an index that is not resolved. A map over a resolved index's
    tensors ({!walk}) that changes its positions or tables must change what
    [resolve] computed to match, or resolve the result again: the stores
    would otherwise follow the old positions. A whole or packed index
    addresses no pool, and [resolve] returns it unchanged. *)

val store : 'd t -> ('a, 'b, 'd) Nx.t -> ('a, 'b, 'd) Nx.t -> ('a, 'b, 'd) Nx.t
(** [store index values pool] is {!extend}'s [pool'], [pool] with [values]
    stored where the call's tokens sit, without the read. On a whole index it
    is [pool].

    Raises [Invalid_argument] if [values] does not have the shape {!extend}
    takes. *)

val pages : 'd t -> 'd Nx.int64_t option
(** [pages index] is [Some p] on an index with a table and no selection: [p], of
    shape [[| batch; context |]], holds at [p.(b).(j)] the slot lane [b] reads
    at column [j], and [-1], or a negative entry of the table, at the columns
    the laws list as never read. Under a {!draft} its last [seq] columns are the
    slots the call's tokens store at, [-1] for padding. It is a page table of
    pages of one slot, as {!Nx.val-attention}'s [Paged] reads a pool, and
    {!extend}'s [seen] is [Nx.take ~axis:0 p pool']. It is [None] on a whole or
    packed index, whose columns are the call's tokens, and under a selection,
    whose tokens each read their own columns. *)

val lengths : 'd t -> 'd Nx.int64_t option
(** [lengths index] is [Some l] on an index with a table, without a selection or
    a {!draft}: [l], of shape [[| batch |]], holds at [l.(b)] the number of
    columns that stand at or before lane [b]'s greatest position [p]. That is
    [(p + 1) / m] in blocks of [m] positions ({!val-every}), [p + 1] for
    positions, at most {!context}, and [0] for a lane of padding. No token of
    the lane sees a column from [l.(b)] on, under {!mask} or {!visible}, so it
    is {!Nx.val-attention}'s [lengths] for keys read through {!pages}: an
    attention then reads no tile of keys past it, where it would read the
    table's whole width. {!Attention.cached} passes it.

    It is [None] where the columns a token sees end at no lane's bound: on a
    whole or packed index, whose columns are the call's tokens and whose last
    column is every lane's last token, under a selection, whose tokens read
    their own columns, and under a draft, whose last [seq] columns are the
    call's tokens. *)

val mask : 'd t -> 'd Nx.bool_t
(** [mask index], of shape [[| batch; seq; context |]], is which columns of
    {!extend}'s [seen] each token sees: those that stand at or before its
    position, and under the index's {!window} only the last of them. On a whole
    index the columns are the call's tokens, and a token sees those of its own
    sequence ({!packed}); padded ones are hidden. A hole is hidden. Under a
    {!draft} its last [seq] columns are the call's tokens, seen as {!draft}
    says, and a draft token that stores at [-1] is hidden. A padded token sees
    none. Under a selection it has shape [[| batch; seq; k |]] and says
    which of its chosen columns each token sees. *)

val visible : 'd t -> 'd Nx.pair -> 'd Nx.bool_t
(** [visible index] is {!mask} as the mask of {!Nx.val-attention} over
    [[| batch; heads; seq; context |]], [k] in place of [context] under a
    selection: at a pair it holds where [mask index] holds at the pair's
    lane, token and column, whatever the heads, except at a hole, which it
    shows (below). {!Attention.cached} attends
    under it. Without a selection or a {!draft} it reads the pair's
    coordinates and the tokens' positions, so no array of
    [[| batch; seq; context |]] is stored, and holds at a hole, whose entry
    of {!pages} hides it from an attention that reads through them; with
    one it reads [mask index].
    Either way the attention raises unless its keys are [context] wide, [k]
    under a selection, as {!extend}'s [seen] are. *)

(** {1:rings Rings}

    A {e ring} of [r] slots is a tensor of shape [[| batch; r; ... |]] that
    holds, for each lane, the values at its sequence's last positions: the value
    at position [p] is at slot [p mod r] of the lane's row. A ring has a batch
    axis and follows its lane, so lanes that name one sequence ({!make}'s [row])
    keep a ring each and do not read each other's tokens through it. *)

val recent :
  reach:int ->
  'd t ->
  ('a, 'b, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t * ('a, 'b, 'd) Nx.t
(** [recent ~reach index values ring] is [(seen, ring')], for a layer whose
    tokens read the [reach] values before them in their sequence, as a causal
    convolution does, with [values] and [ring] of any dtype:

    - [values], of shape [[| batch; seq; ... |]], holds one value per token.
    - [seen], of shape [[| batch; reach + seq; ... |]], holds each lane's tokens
      in its last columns and, in the [reach] columns before them, the values at
      the [reach] positions before its first token, read from [ring]. It is zero
      before position [0], in the columns before that history, and throughout a
      lane of padding.
    - [ring'] is [ring] with each lane's tokens stored, the last [r] of them. A
      lane of padding keeps its ring, value for value.

    {!Conv.apply} over [seen], without padding and with a filter that spans
    [reach + 1] positions, gives each token the causal convolution of its whole
    sequence.

    The history is read by slot. The column of position [q] is slot [q mod r] of
    [ring], which holds the value last stored at a position congruent to [q]
    modulo [r]. Let [top] be one past the greatest position the lane has stored
    since it last stored position [0]. A call whose first token is at [p] reads
    its sequence's values if [top - (r - reach) <= p <= top]. It may then
    continue where the lane stopped, or from up to [r - reach] positions before
    [top], as after a draft whose last tokens are rejected, and it stores those
    positions again. A store never lowers [top]. With [r = 6] and [reach = 3],
    after positions [0] to [13] a call at [11] reads the values at [8] to [10].
    A later call at [10], four before [top], reads at position [7] the value
    stored at [13], which holds slot [1]. A call at [0] reads nothing of [ring]
    and starts [top] again.

    [recent] depends on [index] through each token's position alone, padding as
    {!positions} gives it. It reads no table, and {!window}, {!select} and
    {!val-every} do not change it. On a whole index every lane starts at
    position [0], and [ring'] is [ring].

    A lane holds one run of one sequence. Its tokens follow its padding at
    consecutive positions, as {!rows} lays them. A lane with padding after a
    token, with a position skipped or repeated, or that starts a sequence at
    position [0] after other tokens is refused. Where [seq] is above [1] and
    [index] is not whole, that is a check of the positions ({!Nx.check}). It
    raises at the call on the host, as a compiled call returns, and at a wait on
    another set.

    Raises [Invalid_argument] on a {!draft} or {!packed} index, whose lanes are
    not one run of consecutive positions each, if [reach] is not positive or
    exceeds [r], if [values] or [ring] does not have that shape, or, by that
    check, if a lane is laid otherwise. *)

(** {1:sequence Sequence state}

    A layer that keeps a state per sequence, a recurrent matrix for instance,
    holds it in a pool of the [Sequence] store and reads and writes it here.
    Each raises [Invalid_argument] on an index of {!make} or {!rows}, which
    names no slot of that store, and on a {!draft}. Each is differentiable
    through Rune in its tensors. *)

val read : 'd t -> (('v, 's, 'd) Nx.t, [ `Sequence ]) pool -> ('v, 's, 'd) Nx.t
(** [read index p] is each lane's state, [[| batch; entry… |]], at its slot;
    zero for padding and for a lane whose first position is [0]; zeros on a
    whole or packed index. A layer that reads a state must {!write} the next
    one: a state read and not written stays as it was. *)

val write :
  'd t ->
  (('v, 's, 'd) Nx.t, [ `Sequence ]) pool ->
  ('v, 's, 'd) Nx.t ->
  (('v, 's, 'd) Nx.t, [ `Sequence ]) pool
(** [write index p u] is [p] with each lane's state of [u],
    [[| batch; entry… |]], at its slot; a lane of padding writes nothing. On a
    whole or packed index it is [p].

    Raises [Invalid_argument] if [u] has another shape. *)

(** {1:structure Structure} *)

val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd t -> 'e t
(** [walk c index] walks an index at [c]'s path: [Nx.Ptree.v walk] is its
    structure, for the signature of a compiled step and for {!Nx.Ptree.map} over
    its tensors. Its leaves are the index's tensors, its tables of blocks, its
    window's size, its selection, its draft and what {!resolve} computed
    included: int64, and bool for a draft's [sees]. It reports what a
    compiled program depends on beyond them. In walk order:
    - [tokens] reports case ["whole"] for an index built by {!whole}, or
      ["packed"] for one built by {!packed}, then walks its positions at
      [tokens.pos]; or case ["lanes"] for one built by {!lanes}, then the room's
      [batch] and [length] at [tokens.batch] and [tokens.length], then the
      positions; or case ["tabled"], then whether [row] is present and, if it
      is, [row] itself at [tokens.row], the positions at [tokens.pos], the table
      at [tokens.table], and at [tokens.blocks] the number of tables of blocks,
      each reporting its block size before its table at [tokens.blocks.]{e i};
    - [every] reports the block size the index reads in ({!val-every}), [1] when
      it reads positions;
    - [window] reports whether a {!window} is set and, if it is, walks its size
      at [window];
    - [columns] reports whether a selection ({!select}) is present and walks it;
    - [draft] reports whether a {!draft} is present and walks its slots at
      [draft.slots] and its [sees] at [draft.sees];
    - [resolved] reports whether the index is {!resolve}d and, if it is, walks
      the slots its tokens store at at [resolved.stores], then reports whether
      it has pages and walks them at [resolved.pages], then whether it has
      lengths and walks them at [resolved.lengths].

    Two indices share a compiled program only if they agree on all of these
    reports; one that differs, such as one with a window and one without,
    compiles its own. *)

val place : 'e Nx.Placement.t -> 'd t -> 'e t
(** [place at index] is [index] with its tensors whole on each device of [at]
    ({!Nx.Placement.closed}[ (]{!Nx.Placement.uncut}[ at)]), as {!Nx.place}: an
    index made from OCaml values ({!rows}, {!whole}, {!packed}) lies on the
    host, and a model on other devices reads it where it computes. Its tensors'
    leading axes differ (tokens, rows, slots), so no cut of [at] applies to all
    of them. *)

(**/**)

val walk_store : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'k store -> 'k store
(** [walk_store c s] reports [s] at [c]'s path as {!walk_pool} does, for a
    record whose arrays below that path all hold entries of [s], as
    {!Attention.Cache.walk} walks one. {!leaves} gives each array the store last
    reported on its path. *)

val for_store :
  fn:string -> ?only:'d Nx.int64_t -> [ `Positions ] store -> 'd t -> 'd t
(** [for_store ~fn ~only store index] is [index] as a layer over a pool of
    [store] reads it, for {!Attention.Cache.attend}: in blocks of the store's
    [every] positions, under a {!window} of its [reach] if it has one, and with
    [only] the selection of the columns holding the positions [only] names,
    [[| batch; seq; n |]], [-1] for none.

    Raises [Invalid_argument], naming [fn], if the store's fields are not
    positive, the index has a {!window}, lacks a table of the store's blocks or
    reads other blocks, its width passes the store's [ceil (context / every)]
    columns, or [only] does not have that shape or is given on a {!draft} or
    {!packed} index. *)

(**/**)
