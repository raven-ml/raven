(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Sorts and numberings: plans of the sort kernels (nx_metal.mli's Sorts and
    numbering).

    A sort takes one of four paths by its slices' length, the elements it keeps
    and its estimates: a block sort in a group's threadgroup memory, a radix
    select of the kept elements then their block sort, an LSD radix sort through
    workspace, or a sort of runs in groups then merges of pairs of runs through
    workspace. A numbering sorts its rows a word at a time by the radix passes,
    then numbers them. Every launch's estimate is within {!Plan.allowed}: work
    that grows with the extents runs as launches of ranges of its units. *)

val sort :
  gpu:Plan.gpu ->
  axis:int ->
  descending:bool ->
  values:('v, 's) Nx_array.t ->
  positions:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  ('v, 's) Nx_array.t ->
  (Plan.t option, Nx_array.answer) result
(** [sort ~gpu ~axis ~descending ~values ~positions x] plans the sort of [x]'s
    slices along [axis] into [values] and [positions], [gpu] as {!Loop.map}
    takes it. It is [Ok None] where no slice keeps an element, and
    [Error Declined] where one unit of every path's work passes
    {!Plan.allowed}[ ()]. Where the values or positions share a byte with [x], a
    block, one run or radix sort reads a copy of [x] in workspace.

    nx.metal has checked the call: its shapes fit. *)

val unique :
  gpu:Plan.gpu ->
  ids:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  first:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  counts:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  count:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  (int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  (Plan.t option, Nx_array.answer) result
(** [unique ~gpu ~ids ~first ~counts ~count keys] plans the numbering of [keys]'
    rows, [gpu] as {!Loop.map} takes it. It is [Error Declined] where one unit
    of its work passes {!Plan.allowed}[ ()].

    nx.metal has checked the call: its shapes fit. *)

exception Too_long
(** The exception {!order} raises where one unit of its work passes
    {!Plan.allowed}[ ()]. *)

val order :
  Plan.builder ->
  keys:int ->
  bits:int ->
  count:int ->
  n:int ->
  values:int ->
  positions:int ->
  unit
(** [order b ~keys ~bits ~count ~n ~values ~positions] adds to [b], after its
    other launches, those of a stable sort of [count] slices of [n] uint32 keys
    below [2{^bits}] in [b]'s workspace, planned for {!Plan.gpu_of}[ b]. Slice
    [z]'s keys lie from byte [keys + 4 n z]; its sorted keys go from byte
    [values + 4 n z], and the position in the slice of each, as int64, from byte
    [positions + 8 n z]. Equal keys keep their order. A slice of at most a
    block's length sorts in a block, a longer one in [max 1 ⌈bits / 8⌉] radix
    passes, with 64-bit counts where [n] is at least [2{^32}].

    The keys', values' and positions' bytes share none. Past a block, the sort
    takes the workspace of a radix sort of 4-byte elements and
    [max 1 ⌈bits / 8⌉] key bytes (nx_metal.mli's Memory), its second buffer in
    the positions where [n] is below [2{^32}]: pieces past [b]'s ({!Plan.take}),
    given back once its launches are added ({!Plan.release}). It adds no launch
    where [count] or [n] is [0].

    Raises [Too_long] where one unit of its work passes {!Plan.allowed}[ ()],
    and [Invalid_argument] if [bits] is not in \[0; 32\] or [count] or [n] is
    negative. *)

type region = { slot : int; at : int }
(** The type for bytes of a builder's slot from byte [at]. *)

(** The type for an entry key's width: 4 bytes where its targets are at most
    [2{^32}], else 8. *)
type keys = Keys_32 | Keys_64

(** The type for the number of entries a sort takes: [Host c], or
    [Device (r, bound)], the int64 word at [r] that an earlier launch of the
    call writes, at most [bound]. *)
type count = Host of int | Device of region * int

type layout = {
  keys : int;
  positions : int;
  position_bytes : int;
  payload : int;
  bytes : int;
}
(** The type for where {!entries} writes in [bytes] of a region: the sorted keys
    from byte [keys], their positions of [position_bytes] bytes from [positions]
    and their payload words from [payload]. *)

val layout : keys -> payload:bool -> count:int -> layout
(** [layout k ~payload ~count] is where {!entries} writes [count] entries of [k]
    keys, with a payload where [payload], each part from a multiple of 8 bytes.
    Positions take 4 bytes where a payload is given and [count] is below
    [2{^32}] ({!bound_sorts}' [wide] in tests), else 8. *)

val entries_bytes : keys -> payload:bool -> count:int -> int
(** [entries_bytes k ~payload ~count] is the most workspace bytes past a
    builder's pieces that {!entries} of at most [count] entries takes at once.
*)

val entries :
  Plan.builder ->
  keys ->
  targets:int ->
  count:count ->
  ?payload:region ->
  out:region ->
  region ->
  (unit, Nx_array.answer) result
(** [entries b k ~targets ~count ~payload ~out keys] adds to [b], after its
    other launches, planned for {!Plan.gpu_of}[ b], those that sort the entries'
    keys of width [k] at [keys], each below [targets], ascending and stable,
    into [out] at {!layout}'s offsets for [count]'s bound: the sorted keys; each
    one's index in [keys]; and where [payload] is given, payload's 4-byte word
    at that index. A key at or past [targets] is not checked and sorts anywhere.
    Under [Device (r, bound)], the entries are the first [max 0 (min c bound)],
    [c] the signed word at [r] when the launches run; [out] past them is
    unspecified, so a later launch that reads [out] reads the same word. The
    launches read [keys], [payload] and the count and write none of them; [keys]
    and [payload] must share no byte with [out]. The workspace they take past
    [b]'s pieces is given back before [entries] returns ({!Plan.release}), and
    [out] holds a pass's buffer until the last pass writes it. It adds no launch
    where the count or bound is [0].

    It is [Error Declined] where one unit passes {!Plan.allowed}[ ()]; [b] then
    holds some of its launches.

    Raises [Invalid_argument] if the count or bound is negative, if [targets] is
    below 1 where the count or bound is positive, or if [k] is [Keys_32] and
    [targets] is past [2{^32}]. *)

type format
(** The type for how an element's bits become its key: kernels/keys.h's format
    of a dtype. *)

val format : ('v, 's) Nx_array.Dtype.t -> format
(** [format dt] is [dt]'s key format. *)

val put_key :
  Bytes.t -> at:int -> format -> descending:bool -> nan_greatest:bool -> unit
(** [put_key w ~at f ~descending ~nan_greatest] writes the words of [f]'s keys
    into [w] from word [at], in {!Kernels.key_kind}'s order: the ascending keys,
    or their complements where [descending]. Every NaN keys above every number
    in ascending keys, and in descending ones below, or above where
    [nan_greatest]: a scatter's [Min] keeps the least number or a NaN. *)

(**/**)

val of_facts :
  gpu:Plan.gpu ->
  axis:int ->
  descending:bool ->
  shares:bool ->
  values:Operands.operand ->
  positions:Operands.operand ->
  Operands.operand ->
  (Plan.t option, Nx_array.answer) result
(** [of_facts ~gpu ~axis ~descending ~shares ~values ~positions x] is {!sort}'s
    plan of a call whose values, positions and [x] have those facts, [shares]
    whether [x] shares a byte with the values or positions, which makes a way
    whose launches that store read [x] sort a copy of it. It reads no buffer, so
    tests plan calls of any length. *)

val bound_sorts : parts:int -> wide:int -> unit
(** [bound_sorts ~parts ~wide] makes a radix pass cut a slice into at most
    [parts] parts in place of {!Kernels.sort_parts}, more only where a part's
    launch would pass {!Plan.allowed}[ ()], and a slice of at least [2{^wide}]
    elements take 64-bit positions and counts whose low words carry at bit
    [wide], in place of [2{^32}] and 32. It applies to calls planned after it
    returns. For tests.

    Raises [Invalid_argument] if [parts] is not in \[1; {!Kernels.sort_parts}\]
    or [wide] not in \[1; 32\]. *)

(** The type for the path of a sort: the least estimate's, or a block sort, a
    radix sort, or runs and merges. *)
type path = Estimate | Block | Radix | Merge

val bound_path : path -> unit
(** [bound_path p] makes a sort take path [p] in place of the least estimate's:
    [Block] and [Merge] where its slices have at most the block's length,
    [Merge] only where they fill more than half of a run; [Radix] and [Merge]
    past it where they keep more than a quarter of it, [Merge] only up to
    [2{^31}] elements. It applies to calls planned after it returns. For tests.

    Raises [Invalid_argument] at a call planned under it whose slices cannot
    take [p]. *)

(** The type for the plan of a sort whose slices step by more than one element:
    by the lesser estimate, read where they lie, or copied contiguous first. *)
type outer = Estimate | Strided | Transposed

val bound_outer : outer -> unit
(** [bound_outer o] makes a sort of elements of a byte or more, whose slices
    step by more than one element, plan [o]: [Strided] reads them where they
    lie, [Transposed] copies them contiguous into workspace first, and
    [Estimate], the initial value, takes the plan of the lesser estimate, but
    reads 1-byte elements of an x of at most 32 MiB where they lie. It applies
    to calls planned after it returns. For tests. *)

val bound_positions : int -> unit
(** [bound_positions p] makes a select's rounds and block sort take at least [p]
    bytes of position, in place of 1, so that tests reach 8-byte positions with
    small arrays. It applies to calls planned after it returns. For tests.

    Raises [Invalid_argument] if [p] is not in \[1; 8\]. *)

(**/**)
