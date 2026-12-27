(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** {!Nx.attention} under {!Rune.jit} against a float64 reference.

    A case draws query rows, keys and values on the host, in float32 rounded
    to its dtype, places them on a set of devices and compiles the call
    there. The reference is the host's eager call of the same rounded values
    in float64, and [M], each element's [Σ p |v|], the same call over [|v|].
    The compiled [o] and [lse] hold nx.mli's bound read with rune.mli's
    constants: the compiled [Nx.logsumexp]'s [ε], and, for a narrow float,
    the weights rounded once to [v]'s dtype. *)

(** The type for masks. *)
type mask =
  | Unmasked
  | Causal
  | Window  (** Causal over the last 8 keys. *)
  | Documents  (** Captured document ids of queries and keys, sorted. *)
  | Positions
      (** Captured positions of queries and keys, as a key cache's: each
          query sees the keys at or before its own position, the first
          query's at the keys' middle. *)
  | Blocks  (** A captured table of visible blocks of 4 by 4 pairs. *)
  | Opaque
      (** Causal through floats, which a tile's ranges cannot class: each
          tile of the diagonal votes. *)
  | Spans
      (** Captured bounds of each query's run of 161 keys, along the lead
          axes and the queries, rising with a jitter, of int64 for an even
          seed and uint16 for an odd one: tiles hidden, shown and in
          part. *)
  | Reach
      (** The keys within a captured scalar's reach of the query,
          [k > q - w]: at an even seed [w] is [2{^62}], wider than every
          position, so that the mask shows every pair; at an odd seed [w]
          is [100] and the mask causal too. *)

type t = {
  dtype : Nx.Dtype.any;  (** float16, bfloat16, float32 or float64. *)
  lead : int;
  hq : int;
  hk : int;
  tq : int;
  tk : int;
  dk : int;
  dv : int;
  page : int option;  (** Paged by pages of this many keys. *)
  holes : bool;  (** Some table entries out of range. *)
  lengths : int array option;  (** One a lead index, within [[0, tk]]. *)
  starts : int array option;
      (** One a lead index, of any value: before the keys, within them or past
          them. *)
  mask : mask;
  alibi : bool;  (** A score program reading captured slopes. *)
  rising : bool;  (** Scores that rise along the keys. *)
  positive : bool;  (** Values all positive. *)
  nans : bool;
      (** NaN in the values and keys outside each row's [\[start, length)],
          which no row reads. *)
  zeros : bool;
      (** Scores 2000 lower at keys before 64 and values [-0] from key 64
          on: where a row sees a key of each, every weighted value is zero
          in the accumulator. Dense keys only. *)
  faint : bool;
      (** Every key's score but the first's 11 below it, whatever the query
          and key, and the first key's values [0]: each other weight is
          about [2{^-15.9}] of the first's, below float16's smallest normal,
          and [o] is their sum alone. Dense keys only. *)
  keep : bool;
      (** A keep capturing a bool array of four pairs in five kept: the value
          products of the others drop past the rows' sums. *)
  seed : int;
}
(** The type for cases. *)

val pp : Format.formatter -> t -> unit

val gen : Nx.Dtype.any list -> t Windtrap.Gen.t
(** [gen dtypes] draws cases of [dtypes]: one to three lead indices, heads of
    [1/1], [8/8], [8/2] and [8/1], [tq] and [tk] around the tiles' edges ([0] to
    [2], [7] to [9], [15] to [17], [31] to [33], [63] to [65]), each mask, pages
    of 16 keys and of fewer with entries out of range, lengths of [0], [1] and
    [tk], starts before the keys, at tiles' edges, at [tk - 1], [tk] and past
    it, and the adversarial rows: positive values, rising scores, sums of zeros,
    faint weights. *)

val examples : Nx.Dtype.any list -> t list
(** [examples dts] is cases each draw may miss, of [dts] in turn: a decode step
    of 64 query heads over 8 key heads and 1000 keys, which splits its keys;
    prefills of 300 rows with no mask and rising scores, under [Window] with
    positive values, [Documents], [Blocks] with ALiBi, [Opaque] with lengths and
    NaN past them, and [Spans] at an odd and an even seed; zero-size shapes,
    values of no column, 40 rows over paged keys with entries out of range, keys
    of 768 dimensions, the decode step's window of 128 keys by a start, which
    leaves some runs of its keys empty, NaN before two starts, one negative,
    under [Opaque], and pages of 16 keys before a start, one at the length.
    Then, of [dts]'s float32, bfloat16 and float16 where it has them: a float32
    prefill of 300 rows under [Blocks] with ALiBi, whose gradients underflow;
    gpt-oss's decode step under captured positions over 200 keys; 1000 faint
    weights on positive values, which fails the bound where a product drops
    float16's subnormal weights; and a prefill of 300 rows under [Reach]'s
    causal window of 100 keys. Last, of each dtype, a prefill of 128 rows of
    sums of zeros. *)

val edge_examples : Nx.Dtype.any list -> t list
(** [edge_examples dts] is cases of each of {!gen}'s [tq] and each of its [tk],
    [0] to [65] and either side of the tiles' edges of 16 and 32 keys, over
    which every other choice {!gen} draws is made at least once: each of [dts],
    one to three lead indices, each pair of heads, each mask, pages of 16 and of
    5 keys, holes, lengths of [0], [1], [tk] and between, starts within the keys
    and at [tk - 1], ALiBi, the adversarial rows and keeps, and each of its [dk]
    and [dv]. *)

val host_examples : t list
(** [host_examples] is cases of what tells a host's programs apart, which have
    no tiles of keys. Each of float16, bfloat16, float32 and float64 meets dense
    keys, dense keys whose mask lets a host compute the rows in blocks, pages
    with entries out of range, and an odd count of rows or keys. Each mask comes
    at least once, as do lengths and starts, both of them in blocks of rows
    whose second sees none of the first keys, a keep, rising scores, NaN that no
    row reads, no row, no key, no column, and a decode step of 64 query heads
    over 8 key heads and 1000 keys. The ALiBi and the faint weights of
    {!examples}, and its sums of zeros of each dtype, are among them. *)

val kernel_examples : Nx.Dtype.any list -> t list
(** [kernel_examples dts] is cases of a GPU kernel's shapes, of [dts]'s bfloat16
    and float16 where it has them: keys of 24 dimensions and values of 72, a
    tensor core's step of K; keys and values of 96 and 128 dimensions, the
    derivative's kernels of wider heads; rows and keys of 7 and 9 with a key
    head a query head, either side of Metal's tiles of 8; and prefills of 300
    rows under [Reach], whose tiles a tensor core's mask shows whole hide pairs
    by a row's length, by its start, or by page entries out of range over 320
    keys. *)

val redrawn : t list -> t Windtrap.Gen.t
(** [redrawn cases] draws a case of the form of one of [cases]: its dtype,
    shapes, mask, pages and options, with a seed of the same parity, which
    [Spans] and [Reach] read, lengths drawn anew where it has them, [0], [1],
    [tk] and between, and starts as {!gen} draws them where it has them. A
    compiled call of a drawn case reads its values from the arguments and
    captures of that form's program. *)

val heads : Nx.Dtype.any list -> t list
(** [heads dts] is cases of each of [dts] whose keys and values have [36], [64],
    [110], [160], [256] and [1024] dimensions, then [256] over [36] and [64]
    over [1024], each under a mask of its own and with lengths, over two tiles
    of keys and of rows. Dense keys only. *)

val law_call :
  ?wide:bool ->
  (module Nx.Devices with type d = 'd) ->
  t ->
  (float array * float array, 'd) Batch.call
(** [law_call ~wide s c] is [c]'s compiled call on [s]'s devices, its [o] and
    [lse] read as float64. Where [wide] (default where [c]'s dtype is float64),
    the call accumulates in float64, else in float32. *)

val law_check :
  ?composed:bool ->
  ?wide:bool ->
  t ->
  (unit -> float array * float array) ->
  unit
(** [law_check ~composed ~wide c compiled] checks [compiled ()], what
    {!law_call} reads, within nx's bound of the host's eager float64 call. Where
    an element of [o] is a sum of zeros, every [p |v|] of the reference zero, it
    is [+0]. Where [composed] (default [false]), the reference is the softmax of
    [c]'s dense scores, masked and rewritten, times [v], in float64, of dense
    keys only, and the law makes no demand of {!Windtrap.cover}. [wide] is
    {!law_call}'s. *)

val zero_sums : (module Nx.Devices) -> Nx.Dtype.any -> unit
(** [zero_sums s dt] checks that each of 32768 rows of [dt], float32 or
    narrower, compiled on [s]'s devices in a float32 accumulator, is [+0] where
    its keys [0] to [63] score 200 below its keys [64] to [127]: the first keys'
    weights underflow to zero, their values are [-1] and the others' [-0]. With
    so many rows, every target runs each row's keys in one kernel, which no
    combine of key splits follows. *)

val grad_law :
  ?composed:bool -> ?wide:bool -> (module Nx.Devices) -> vmap:bool -> t -> unit
(** [grad_law s ~vmap c] checks the gradient in the query, keys and values of a
    loss over [c]'s [o] and [lse], compiled on [s]'s devices, against the host's
    eager float64 gradient within the bound rune.mli's numerics compose, and
    that the call is compiled. Where [vmap], the compiled gradient is that of
    each lead index, mapped by {!Rune.vmap}.

    Where [composed], the reference is {!law_check}'s composition's. Where
    [wide] (default where [c]'s dtype is float64), the call accumulates in
    float64, else in float32.

    Raises [Invalid_argument] if [vmap] and [c] has pages, lengths or a [Spans]
    mask, whose arrays vary along the lead axes. *)

val grad_call :
  ?wide:bool ->
  (module Nx.Devices with type d = 'd) ->
  vmap:bool ->
  t ->
  (float array list, 'd) Batch.call
(** [grad_call ~wide s ~vmap c] is {!grad_law}'s compiled gradient of [c] on
    [s]'s devices, its cotangents of the query, keys and values read as float64.

    Raises [Invalid_argument] as {!grad_law} does. *)

val grad_check :
  ?composed:bool ->
  ?wide:bool ->
  vmap:bool ->
  t ->
  (unit -> float array list) ->
  unit
(** [grad_check ~composed ~wide ~vmap c compiled] is {!grad_law} of [c],
    [compiled ()] being what {!grad_call} reads. *)

val jvp_call :
  ?wide:bool ->
  (module Nx.Devices with type d = 'd) ->
  t ->
  (float array list, 'd) Batch.call
(** [jvp_call ~wide s c] is the tangents of [c]'s [o] and [lse] along tangents
    of its query, keys and values, or by its seed of a strict subset of them,
    compiled on [s]'s devices and read as float64. [wide] is {!grad_law}'s.

    Raises [Invalid_argument] if [c] has pages. *)

val jvp_check :
  ?composed:bool -> ?wide:bool -> t -> (unit -> float array list) -> unit
(** [jvp_check ~composed ~wide c compiled] checks [compiled ()], what
    {!jvp_call} reads, against the host's eager float64 tangents within a bound
    composed as {!grad_law}'s. [composed] and [wide] are {!grad_law}'s. *)

val subsets_law : (module Nx.Devices) -> t -> unit
(** [subsets_law s c] checks that the gradient in each strict subset of the
    query, keys and values of {!grad_law}'s loss, the others captured, compiled
    on [s]'s devices, gives the bits of the gradient in all three at those
    operands, and that each call is compiled. The call accumulates in float32.
*)

val subset_examples : t list
(** [subset_examples] are {!subsets_law}'s cases in float32: dense keys, which
    attention's own kernels differentiate on a GPU, and paged ones. *)

val uncopied :
  ?dims:int -> (module Nx.Devices) -> grad:bool -> Nx.Dtype.any -> unit
(** [uncopied ~dims s ~grad dt] checks that a compiled call of attention over
    [dt] on [s]'s devices, keys and values of [dims] dimensions (default
    [64]), and where [grad] its compiled gradient in the query, keys and
    values of [o] and [lse], compile only kernels of attention's own:
    each result is the storage its kernel wrote, uncopied. *)

val same_tiles :
  Tolk.Renderer.t -> Nx.Dtype.any -> q:int array -> k:int array -> bool
(** [same_tiles r dt ~q ~k] is [true] iff on [r] a compiled attention over
    queries and keys of [dt] shaped [q] and [k], [[lead…; heads; rows;
    dims]], takes the same tiles over values of no column and of [dims]
    columns. *)

val lse_only :
  (module Nx.Devices) ->
  bits:bool ->
  rows:int ->
  dims:int ->
  Nx.Dtype.any ->
  string list
(** [lse_only s ~bits ~rows ~dims dt] checks that a compiled call of
    attention over [rows] batches of 4 heads of 256 rows of [dims]
    dimensions of [dt], its values of no column, has no output and no value
    cotangent columns, and where [bits] gives the [lse] bits of the same
    call over values of [dims] columns, and from an [l̄se] cotangent alone
    the query's and keys' cotangents of that call with [ō = 0]. It is the
    names of the kernels the lse-only call compiles. *)

val lse_only_bound :
  (module Nx.Devices) ->
  Tolk.Renderer.t ->
  Nx.Dtype.any ->
  rows:int ->
  dims:int ->
  unit
(** [lse_only_bound s r dt ~rows ~dims] checks that {!lse_only}'s call of [rows]
    batches holds rune's bound ({!law_check} and {!grad_law}), run at one batch,
    after checking that it takes tiles of as many keys on [r]. *)

val apart : (module Nx.Devices) -> Nx.Dtype.any -> unit
(** [apart s dt] checks that a compiled call returning one attention's [o]
    twice, and transposed, on [s]'s devices, returns three arrays of [o]'s
    elements, no two sharing memory. *)

val stacked : ?axis:int -> (module Nx.Devices) -> Nx.Dtype.any -> unit
(** [stacked ~axis s dt] checks that a compiled call stacking two attentions'
    [o] over [dt] on [s]'s devices along [axis] (default [0]) gives the bits
    of each attention compiled on its own, and, along the first axis,
    compiles only kernels of attention's own, each writing its row of the
    stack. *)

val unaligned : dims:int -> (module Nx.Devices) -> Nx.Dtype.any -> unit
(** [unaligned ~dims s dtype] checks on [s] that the gradient of attention over
    [dims] columns holds the same bits where an operand of its kernels starts
    off a multiple of 16 bytes as where none does: where its cotangent is a view
    one element into an array, and where its output is a row of a scan's
    stack. *)

val donated_twice : (module Nx.Devices) -> Nx.Dtype.any -> unit
(** [donated_twice s dt] checks that a compiled call returning one attention
    over [dt] on [s]'s devices twice, each result taking the memory of a
    donated argument it does not read, gives the undonated call's bits in
    both, apart. *)

val donated : (module Nx.Devices) -> Nx.Dtype.any -> unit
(** [donated s dt] checks that a compiled call of attention over [dt] on [s]'s
    devices whose result takes the memory of a donated argument it does not
    read compiles only kernels of attention's own, holds the result's bytes
    less than the undonated call, gives the undonated call's bits and, where
    the host computes on the device ({!Rig.runs_on_host}), writes the result
    in the argument's memory. *)
