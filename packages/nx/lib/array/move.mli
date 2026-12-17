(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Movements.

    A movement maps the indices of a result to the indices of its argument: the
    result's element at an index is the argument's element at the mapped index.
    Movements are plain data, so code that records or lowers them shares one
    vocabulary, and equal movements, by structural equality, have equal maps.
    Their arrays are immutable, so a movement once built never changes. *)

type range = { start : int; count : int; step : int }
(** The type for the elements [start + j·step], [j < count], of an axis. *)

type window = { axis : int; size : int; step : int; dilation : int }
(** The type for windows along [axis]: window [w]'s element [j] is the axis's
    element [w·step + j·dilation], [j < size]. *)

(** The type for movements. *)
type t =
  | Reshape of int iarray
      (** [Reshape s'] has shape [s'] and the argument's elements in the same C
          order of indices: element [k] in C order is the argument's element [k]
          in C order. It has as many elements as the argument. *)
  | Broadcast of int iarray
      (** [Broadcast s'] has shape [s'], which has at least the argument's rank.
          Aligned from the right, each extent of the argument is [1] or [s']'s;
          a new axis or an extent-1 one repeats the argument's elements along
          it. *)
  | Permute of int iarray
      (** [Permute p] has, as its axis [i], the argument's axis [p.(i)], or a
          new axis of one element where [p.(i) < 0]. The axes it lists are
          distinct, and each axis of the argument that it does not list has one
          element. The map is a bijection of elements, so it is a view: a
          permutation of the axes, and a squeeze or an unsqueeze that states
          which axes go and come. *)
  | Slice of range iarray
      (** [Slice rs] keeps the elements [rs.(i)] of each axis [i]. [rs] has a
          range per axis, of step not [0] and count at least [0], whose elements
          lie in the axis. A negative step reverses the axis. *)
  | Window of window iarray
      (** [Window ws] has, for each window of [ws], on strictly increasing axes,
          its axis replaced by the number of windows,
          [(d - 1 - dilation·(size - 1)) / step + 1] of an axis of extent [d],
          or [0] where [dilation·(size - 1) + 1] exceeds [d], and a trailing
          axis of extent [size] appended, in axis order. [size], [step] and
          [dilation] are at least [1]. The result's element at
          [(…, w, …, j)] is the argument's element at
          [(…, w·step + j·dilation, …)]. *)

val shape : t -> int iarray -> int iarray
(** [shape m s] is the shape of the result of [m] on an argument of shape [s].

    Raises [Invalid_argument] if [s] or the result's shape has a
    {!Nx_array.Layout.refusal}, or unless [m] applies to [s], as its constructor
    says. The message starts with the constructor's name, as [Move.Broadcast:],
    or with [Move.shape:] where [s] itself is refused, and, where one axis or
    entry is at fault, names it. *)

(**/**)

val covers : ?fill:int -> int iarray -> range iarray array -> bool
(** [covers s regions] is [true] only if every index of [s] lies in a region of
    [regions], each a {!Slice} of [s]. It is [true] where one region holds every
    index, and where the regions are disjoint and hold as many indices as [s],
    unless two ranges of more than one element have steps of different sizes and
    spans that overlap: those count as meeting.

    Kernel libraries skip an assembly's fill where it is [true]. With [fill],
    the bytes that a GPU would fill, it is also [false] where telling would
    take the host longer than the fill takes the GPU (nx_array.h's
    [nx_covers]).

    Raises [Invalid_argument] unless each region fits [s] as {!Slice} requires,
    and [Out_of_memory] if host memory runs out. *)
