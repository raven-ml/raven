(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Rings that hold the last rows of lanes, and the windows drawn from
    them.

    A {e ring} holds the last [capacity] rows of [lanes] lanes, as
    [[capacity; lanes; …]] arrays of a structure ['r], usually transitions
    ({!Transition}). A {e slot} is a position along its capacity axis, and
    holds one row of each lane, written together. A slot's {e age} is the
    number of slots written after it, [0] for the newest. A {e window} is
    [window] consecutive rows of one lane. It may run past the last slot
    into the first, and across the ends of episodes, which its rows' [last]
    and [discount] mark. It is addressed by its {e start}, the slot of its
    first row times [lanes] plus the lane, an int64 in
    [\[0, capacity · lanes)]. A start is {e valid} for [window] when its
    slot has been written and its age is at least [window − 1], so that its
    window ends at or before the newest row. A ring, its draws and its
    windows are arrays, so they go through [Rune.jit].

    The life cycle of a ring is:
    + make it with {!empty}, shaped like one row of the lanes;
    + {!add} each rollout's rows;
    + draw starts with {!uniform}, or by the program's own weights
      ({!section-windows});
    + {!take} the windows at those starts;
    + compute targets over each window ({!Return}).

    A ring holds only arrays and its sizes, so a program never closes one,
    and OCaml's garbage collector frees it.

    This adds a rollout's [rows] to [ring], draws 256 starts valid for
    windows of 3 rows, and takes those windows, rows [[3; 256; …]].
    {[
    let ring, _ = Fehu.Replay.add desc rows ring
    let starts = Fehu.Replay.uniform key ~window:3 ~n:256 ring
    let windows = Fehu.Replay.take desc ~window:3 starts ring
    ]} *)

(** {1:rings Rings}

    {!empty} and {!add} raise [Invalid_argument] if [like] or [rows] has no
    array, an array with no axis, or arrays of different leading extents. *)

type ('r, 'd) t
(** The type for rings of rows ['r] on the device set ['d]. *)

val ptree : ('r, 'd) Nx.Ptree.t -> (('r, 'd) t, 'd) Nx.Ptree.t
(** [ptree desc] describes rings of the rows [desc] describes. Its walk
    reports the capacity and the number of lanes, so [Rune.jit] keeps a
    program per capacity and number of lanes. *)

val empty : ('r, 'd) Nx.Ptree.t -> capacity:int -> like:'r -> ('r, 'd) t
(** [empty desc ~capacity ~like] is a ring of [capacity] rows shaped like
    [like], which is [[lanes; …]]. Each of its arrays lies where [like]'s
    lies, with a capacity axis before its own. It holds no row, and its
    arrays are zeros.

    Raises [Invalid_argument] if [capacity < 1]. *)

val add : ('r, 'd) Nx.Ptree.t -> 'r -> ('r, 'd) t -> ('r, 'd) t * 'd Nx.int64_t
(** [add desc rows ring] is [ring] with [rows], [[T; lanes; …]], written
    after its newest row, wrapping, and the [T · lanes] starts of those
    rows, time first, with the start of lane [i]'s row [t] at position
    [t · lanes + i]. Where [T > capacity] the newest [capacity] rows
    remain, and the starts of the first [T − capacity] rows repeat those of
    the rows that overwrote them. Each array is one [Nx.scatter], in place
    when [ring] is donated ({!Nx.section-moving}).

    Rows must continue the rows before them lane by lane, in the sense that
    row [t + 1] of a lane is the step after row [t], or follows a [last]
    row. Rows that break this make windows that splice unrelated steps,
    which {!take} cannot detect. Rows of lanes started again must go into a
    new ring.

    Raises [Invalid_argument] if an array's rows are not shaped as the
    ring's slots at its path, and as [Nx.Ptree.map2] does if their dtypes
    differ. *)

(** {1:windows Starts and windows}

    Starts are int64 arrays [[n]]. They index any [[capacity · lanes]]
    array, such as {!valid}'s or a program's priorities. A draw by weight is
    [Nx.inverse_cdf] of weights that are [0] where {!valid} is [false]. Each
    function raises [Invalid_argument] if [window < 1]. *)

val valid : window:int -> ('r, 'd) t -> 'd Nx.bool_t
(** [valid ~window ring] is a [[capacity · lanes]] array, [true] at each
    start valid for [window]. *)

val uniform :
  'd Nx.Rng.key -> window:int -> n:int -> ('r, 'd) t -> 'd Nx.int64_t
(** [uniform key ~window ~n ring] is [n] starts drawn uniformly, with
    replacement, among those {!valid} for [window]. It makes one
    [Nx.Rng.randint] over [[n]], so its cost does not grow with the
    capacity.

    Raises [Invalid_argument] if [n < 0]. Fails an {!Nx.check} if fewer than
    [window] of the ring's slots have been written. *)

val take :
  ('r, 'd) Nx.Ptree.t -> window:int -> 'd Nx.int64_t -> ('r, 'd) t -> 'r
(** [take desc ~window starts ring] is the windows at [starts], [[n]], as
    rows [[window; n; …]], time first. Row [k] of window [i] is the row [k]
    steps after the row at start [i]. Its check and its gathers cost
    O([window · n]), whatever the capacity.

    To split the windows across devices, keep the rows whole on each device and
    split [starts]. Each device reads every step of its windows. The placement
    of the stored rows must allow {!Nx.flatten} to merge the slot and lane axes
    ({!Nx.section-routing}).

    Raises [Invalid_argument] if [starts] does not have one axis or the rows
    cannot be flattened where they lie. Fails an {!Nx.check} naming the first
    start out of range or not valid for [window]. *)
