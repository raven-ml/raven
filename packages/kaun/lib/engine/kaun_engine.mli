(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The slots, tables and calls of many sequences served by one model's state.

    A model keeps state in pools of {e slots}, one pool or more per {e store} it
    declares. A {e table} per store names, per {e row} and {e column}, the slot
    holding that column's entry, [-1] for none. The caller owns the pools, the
    tables, the programs that read and write them, and the loop. An engine keeps
    the numbers: free slots, rows, due tokens, and the cells that change.

    A {e sequence} is tokens the caller admits and extends. It keeps one row
    from {!admit} to {!finish}. Its tokens are {e committed}, or {e guesses}
    that {!commit} later keeps or drops; guesses follow every committed token.
    It has {e fed} its first tokens whose entries the state holds; the others
    are {e due}. A {e call} feeds due tokens of the sequences the caller names,
    each in a {e lane}, through the caller's {e step}, the program compiled for
    the call's {!shape}. A call carries {e edits}, cells the step sets in the
    tables before it reads them; edits its shape cannot hold go to {e fixes},
    programs that set them before the step.

    Every slot a call writes holds the entry of a {e prefix}: the sequence's
    {e scope} and its tokens up to the slot's column, or for the [Sequence]
    store the tokens its state has read. A slot freed keeps its prefix until a
    call takes it again. A sequence that has fed nothing {e joins}, at the next
    call that names it, at the longest point [l] below its length and at most
    its committed tokens where the slots hold the prefix of its scope and first
    [l] tokens: in a store without a reach the columns below [l], in a store
    with a reach the columns a token at [l] reads, in the [Sequence] store the
    state after exactly [l] tokens. Its cells then name those slots, the
    least-numbered slot a row names where one holds the prefix, else the one a
    start keeps, and it feeds only the rest. A lane never writes a slot two rows
    name, nor a [Sequence] slot a row has joined; it writes its state at a free
    slot instead.

    The slots keep {e starts}: prefixes a later sequence may join at, with one
    slot per entry a join there reads. While a row names a copy of the entry,
    the start shares a named copy. A sequence keeps a start where it stops,
    where {!keep} asks, every [n] positions of its admitted tokens ({!make}),
    and where it {e parts}: at its join, the longest prefix of its first
    [min committed (length - 1)] tokens that a slot, start or live sequence
    holds, if one holds a longer one. A join keeps the place it lands on and a
    lane those it passes; with a [Sequence] store a lane ends at each. A start
    is {e idle} while no live sequence has fed exactly its tokens; one only a
    stop made ends when one sequence alone goes on from it.

    {e Runs}, each call's fixes then its step, are numbered [1], [2], … from
    {!make} or {!reset}. The {e books} are the tables and the last run's number,
    [0] when fresh, kept in one donated structure with the pools. Every run sets
    its cells through {!apply}, which checks its number, so a run skipped,
    repeated or applied to another state raises at the next wait.

    A sequence's life: {!admit}; {!push} or {!guess}; a {!call} or a {!plan},
    whose runs the caller applies; {!commit} after a call that fed guesses;
    {!finish}. Unless a function's doc says otherwise, it raises
    [Invalid_argument] on a finished sequence, and what it changes in the tables
    reaches them as edits of the next call. The first call of a three-token
    sequence, on an engine of one store:

    {[
    let store =
      Kaun_engine.Positions
        { reach = None; every = 1; context = 1024; bytes = 4096 }

    let e = Kaun_engine.make ~rows:4 ~width:1024 [ (store, 4096) ]
    let s = Result.get_ok (Kaun_engine.admit e ~scope:"" [| 1; 2; 3 |])
    let shape = { Kaun_engine.batch = 1; seq = 16; cells = 64 }
    let c = Kaun_engine.plan e [ shape ] [ s ]
    ]}

    {1:laws Laws}

    + {b One row for life.} A sequence keeps its row until {!finish}.
    + {b Cells name their own prefix.} After a call's edits, a live row's cell
      names a slot holding the prefix of its scope and tokens up to the cell's
      column.
    + {b Distinct targets.} No two lanes of a call write one slot, and none a
      slot another row's cell names.
    + {b Runs in order.} The caller must apply each run once, through {!apply},
      in the order of its number, on the state the last run returned. After a
      raise it must call {!abandon} and keep the state it held, or call {!reset}
      and make fresh books.
    + {b Refusals change nothing.} An [Error] leaves the engine as it was.
    + {b [fed] is held.} Once every run made has run, the state holds a
      sequence's entries for its fed tokens. The engine drops entries, never
      tokens.
    + {b Idle starts go whole, unused longest first.} A call takes slots never
      written, then free slots no start keeps, in the order they became so, then
      gives up the start idle longest, freeing what no other start keeps. The
      slots one function frees go from the latest position down, so a prefix
      loses its end first.
    + {b No hidden work.} Every function returns without waiting, feeds only
      sequences the caller names, and suspends only in {!suspend} and {!plan}. A
      slot that keeps a prefix is free. *)

(** {1:stores Stores and memory} *)

(** The type for stores, as a model's declaration gives them. *)
type store =
  | Positions of { reach : int option; every : int; context : int; bytes : int }
      (** An entry per block of [every] positions below [context]. A token reads
          the entries of the [reach] positions ending at its own, every earlier
          one with [None]. [bytes] is what one slot takes. *)
  | Sequence of { bytes : int }  (** One entry per sequence, its state. *)

type t
(** The type for engines, mutable and not safe to share between domains. *)

type shape = { batch : int; seq : int; cells : int }
(** The type for a step's shape: [batch] lanes of [seq] tokens, setting up to
    [cells] table cells a store. A fix sets [cells] too. *)

val sizes :
  memory:int ->
  rows:int ->
  shapes:shape list ->
  store list ->
  (store * int) list
(** [sizes ~memory ~rows ~shapes stores] is each store, in order, with slots
    that fit [memory] bytes. Each store gets a {e floor} first. With [b] the
    largest [batch] of [shapes], the [Sequence] store's is [rows + b]. A store
    with a reach's is [rows] times the most blocks [reach - 1] consecutive
    positions touch, plus the most blocks a call of [shapes] closes. A store
    without a reach's is [0]. At their floors the [Sequence] store and those
    with a reach never refuse a call of [shapes] whose sequences hold no fed
    guesses. The rest is split among the [Positions] stores so that each holds
    equal positions past its floor.

    Raises [Invalid_argument] if [shapes] is empty, [rows] or a field of a shape
    or a store is below [1], or [memory] does not hold the floors. *)

val make : rows:int -> width:int -> (store * int) list -> t
(** [make ~rows ~width stores] is an engine of [rows] rows and, per store, its
    slots, numbered [0] to [n - 1]; a store's {e index} is its place in
    [stores]. A store's table has [ceil (min width context / every)] columns,
    the [Sequence] store's one. Nothing is admitted, and the next run is number
    [1]. Counts below {!sizes}'s floors are allowed: then {!call} refuses more,
    and {!plan} raises on a sequence whose call alone needs more slots of a
    store than it has.

    Spaced starts are [n] positions apart: 4 times the bytes a start holds
    besides the blocks of stores without a reach (its window's blocks and its
    [Sequence] state), over a position's bytes in those stores, rounded up to
    every [Positions] store's [every]. A spaced start so costs at most a quarter
    of the prefix it keeps. There are none if that is [0] or every store has a
    reach. For two stores of equal bytes, one of reach 128, [n] is 508.

    Raises [Invalid_argument] if [rows] or [width] is below [1], a count is
    negative, a store appears twice, a [Sequence] store has fewer than
    [rows + 1] slots, or a field of a store is below [1]. *)

val context : t -> int
(** [context e] is the longest sequence [e] holds: the least of [width], each
    store's [context], and each reach-less store's slots by [every]. *)

(** {1:sequences Sequences} *)

type sequence = private int
(** The type for sequences, numbered from [0] in order of admission, never
    reused. *)

(** The type for refusals: every row is taken; the tokens pass {!context}; a
    store lacks the free slots a sequence needs. *)
type refusal = No_row | Too_long | No_room of sequence

val admit : t -> scope:string -> int array -> (sequence, refusal) result
(** [admit e ~scope ids] is a new live sequence of the committed tokens [ids] in
    [scope], or [Error No_row] or [Error Too_long]. It joins at its first call.
    Since sequences of a scope share slots by prefix, [scope] must name every
    input other than tokens that decides the state, such as an encoder's output
    or an adapter. Broken, a sequence reads another's entries and nothing
    detects it.

    Raises [Invalid_argument] if [ids] is empty. *)

val push : t -> sequence -> int array -> unit
(** [push e s ids] appends the committed tokens [ids] to [s].

    Raises [Invalid_argument] if [s] has guesses or would pass {!context}. *)

val guess : t -> sequence -> int array -> unit
(** [guess e s ids] appends the guesses [ids] to [s]. A call feeds them as
    tokens and writes [s]'s [Sequence] state to a spare slot.

    Raises [Invalid_argument] if [s] would pass {!context}. *)

val commit : t -> sequence -> int -> unit
(** [commit e s n] makes [s]'s first [n] tokens committed and drops its other
    guesses. [s] has then fed the least of [n] and what it had fed; but with a
    [Sequence] state at a spare, the spare becomes its committed slot if [n] is
    all [s] fed, and otherwise [s] has fed what its committed slot holds. Slots
    past the new [fed], and columns no later token reads ({!call}), are freed
    when no row names them.

    Raises [Invalid_argument] if [n] is below [s]'s committed tokens or above
    its length. *)

val keep : t -> sequence -> int -> unit
(** [keep e s n] keeps a start at [s]'s first [n] tokens once a lane or a join
    reaches them, at once if [s] has fed exactly [n]; a join past [n] drops it.
    For a place a later sequence will part at, such as a prompt's end the next
    prompt shares.

    Raises [Invalid_argument] if [n] is below [1] or [s]'s fed tokens, or above
    its committed tokens. *)

val suspend : t -> sequence -> unit
(** [suspend e s] keeps a start where [s] stopped and frees the slots [s] names
    that no other row names, and [s] has fed nothing. It keeps its row and
    tokens, and joins again at its next call, its own prefix included where no
    call took its slots. *)

val finish : t -> sequence -> unit
(** [finish e s] ends [s]: it keeps a start where [s] stopped, its row is free,
    and so are the slots it names that no other row names. Finishing a finished
    sequence does nothing. *)

val reset : t -> unit
(** [reset e] forgets the state, as after a run raised and lost it. Every slot
    is free and holds no prefix, every live sequence has fed nothing and has no
    guess, no edit is pending, and the next run is number [1]. Rows, scopes,
    committed tokens and {!counts} are kept. The caller must then make fresh
    pools and books ({!books}). *)

val tokens : t -> sequence -> int array
(** [tokens e s] is [s]'s tokens, committed then guesses. *)

type numbers = {
  row : int;
  length : int;
  committed : int;
  fed : int;
  served : int;
}
(** The type for a sequence's numbers: its row, its tokens, its committed
    tokens, its tokens fed once every run made has run, and the number of the
    last step that fed it, or of the last run made at its admission. *)

val numbers : t -> sequence -> numbers
(** [numbers e s] is [s]'s numbers now. *)

(** {1:calls Calls} *)

type lane = { sequence : sequence; first : int; count : int; choice : bool }
(** The type for a call's lanes: [sequence] fed [count] tokens from position
    [first], in the lane's last [count] columns. [choice] holds when the lane
    ends at the sequence's last token, so its last column's output chooses the
    next. *)

type call = {
  shape : shape;
  number : int;  (** The step's run number. *)
  fixes : (int * Nx.host Nx.int64_t list) list;
      (** The fixes, in order: each its run number, below [number], and its
          edits as [edits]. *)
  edits : Nx.host Nx.int64_t list;
      (** Per store, [[| 3; shape.cells |]]: rows, columns and slots of cells
          the step sets first, padded with rows of [-1]. *)
  ids : Nx.host Nx.int64_t;  (** [[| batch; seq |]], [0] at padding. *)
  pos : Nx.host Nx.int64_t;  (** [[| batch; seq |]], [-1] at padding. *)
  row : Nx.host Nx.int64_t;  (** [[| batch |]], [-1] for a lane of padding. *)
  writes : Nx.host Nx.int64_t list;
      (** Per store, the slot each token writes, [[| batch; seq |]], [-1] at a
          token that closes no block or whose block a slot held before the call;
          [[| batch; 1 |]] for the [Sequence] store. *)
  lanes : lane list;  (** In lane order; lanes of padding follow. *)
}
(** The type for calls, in [Cache_index.make]'s format. A cell appears once in a
    call's fixes and edits. *)

val call : t -> shape -> sequence list -> (call, refusal) result
(** [call e shape ss] is the next call, or [Error (No_room s)] for the first [s]
    of [ss] whose writes the free slots cannot hold. Each sequence of [ss] that
    has fed nothing joins; then each is fed, in order, in one lane:
    [min shape.seq] of its due tokens, up to the next kept place with a
    [Sequence] store. A token that closes a block of a [Positions] store writes
    [-1] there if a slot held its prefix's entry before the call, which its cell
    then names as a join would, and a free slot otherwise; a lane writes its
    [Sequence] state in place, or at a free slot when its slot is shared, joined
    or kept for a start, or the lane feeds guesses. The edits name joined and
    held slots, clear freed slots' cells, and name a committed slot again after
    {!commit}. The call then frees each slot of a store with a reach whose
    positions lie below [f - reach + 1] of its row, unless another row names it,
    where [f] is the least of [fed] and committed, or with a [Sequence] state at
    a spare what its committed slot holds. With [ss] empty it feeds nothing.

    Raises [Invalid_argument] if [ss] is longer than [shape.batch] or names a
    sequence twice, a finished one or one with nothing due, or if a field of
    [shape] is below [1]. *)

val abandon : t -> call -> unit
(** [abandon e c] undoes [c] for a caller whose state ran none of its runs: [e]
    is as before the {!call} or {!plan} that returned [c], and the next run
    takes [c]'s first number. A state that ran one of them fails the next run's
    check.

    Raises [Invalid_argument] if [c] is not the last call made, or if a function
    that changes [e] ran since. *)

(** {1:planning Planning} *)

val plan : t -> shape list -> sequence list -> call option
(** [plan e shapes ss] is the next call for the live sequences [ss], given in
    the caller's priority, or [None] if it feeds none of them: none is due, or
    the rules below decline or leave out every due one. A sequence is due what
    it owes after the join its call would make. Those owing one token form one
    {e kind}, fed by the shapes of [seq = 1], the others another, fed by the
    rest. A kind's lanes are its sequences in order, skipping those declined or
    left out, as many as its shape holds, its shape the one whose lanes feed the
    most tokens over them, then the one of fewest [batch * seq]. The kind whose
    lanes, before any is declined or left out, hold the least [served] goes
    first, the first kind on a tie. A sequence that has fed nothing is declined
    unless every store, once it is fed, keeps a free slot for each earlier
    sequence of [ss] that has fed. On [No_room s] [plan] suspends the last
    sequence after [s] in [ss], or else outside [ss], that names slots, and
    tries again; with none left it leaves out the lanes after [s], or [s] when
    it is the last lane, and takes the kind's lanes again.

    Raises [Invalid_argument] if [ss] names a sequence twice or a finished one,
    if a field of a shape is below [1], if [shapes] lacks the kind a due
    sequence needs, or if the first due sequence of [ss], alone in its call,
    does not fit an engine holding nothing else. *)

(** {1:books Books} *)

val books : t -> 'd Nx.Placement.t -> 'd Nx.int64_t list * 'd Nx.int64_t
(** [books e at] is fresh books at [at]: each store's table of [-1], with the
    columns {!make} gives it, and the run number [0]. *)

val apply :
  'd Nx.int64_t list * 'd Nx.int64_t ->
  'd Nx.int64_t ->
  'd Nx.int64_t list ->
  'd Nx.int64_t list * 'd Nx.int64_t
(** [apply (tables, last) number edits] is [tables] with each store's [edits]
    set, a call's or a fix's, and the run number [number], in nx code a caller's
    program runs, compiled or eager. A cell of row [-1] sets nothing. It raises
    [Invalid_argument] at a wait ({!Nx.check}) unless [number] is [last + 1].

    Raises [Invalid_argument] if [edits] and [tables] differ in length or an
    edit is not [[| 3; k |]]. *)

(** {1:counts Counts} *)

type counts = {
  live : int;  (** Sequences admitted and not finished. *)
  free : int array;  (** Free slots, per store. *)
  remembered : int array;  (** Free slots holding a prefix, per store. *)
  calls : int;  (** Calls made. *)
  tokens : int;  (** Tokens fed by calls. *)
  joined : int;  (** Tokens that joins spared feeding. *)
  refed : int;  (** Tokens fed at a position their sequence had fed before. *)
  padding : int;  (** Token positions that calls left empty. *)
  suspensions : int;  (** Sequences suspended, by {!suspend} or {!plan}. *)
}
(** The type for counts, cumulative since {!make} but [live], [free] and
    [remembered]. A call {!abandon} undoes is not counted. *)

val counts : t -> counts
(** [counts e] is [e]'s counts now. *)
