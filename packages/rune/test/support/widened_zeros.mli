(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Selections between a zero and a float widened, by a comparison of the two
    that other values read too. Widening, comparing, selecting and narrowing are
    exact (rune.mli's Numerics), so a compiled call gives eager's bits, a zero's
    sign included: [Nx.where (Nx.less z x') z x'] is [-0.] at [x' = -0.] and
    [z = 0.]. *)

(** The type for comparisons: {!Nx.less}, {!Nx.less_equal}, {!Nx.equal} and
    {!Nx.not_equal}. *)
type cmp = Lt | Le | Eq | Ne

(** The type for the values that read the comparison [p] and the selection
    [m = Nx.where p x' z] or [Nx.where p z x']: [m] alone; [m] and [p], an
    output of its own; [m] and the selection [Nx.where p x' 1.] beside it;
    [Nx.where p x' m]; and [Nx.mul m (Nx.where p x' 1.)]. *)
type use = Alone | Flagged | Beside | Nested | Product

type t =
  | Case : {
      narrow : (float, 'a) Nx.dtype;
      wide : (float, 'b) Nx.dtype;  (** Wider than [narrow]. *)
      z : float;  (** [0.] or [-0.] *)
      cmp : cmp;
      zero_first : bool;  (** [p] compares [z] with [x'], else [x'] with [z]. *)
      value_first : bool;  (** [m] is [Nx.where p x' z], else [... z x']. *)
      use : use;
      narrowed : bool;  (** The float results are cast back to [narrow]. *)
      n : int;
      pattern : float array;  (** [x] repeats it over [n] elements. *)
    }
      -> t
      (** The type for cases: [x] of [narrow], widened to [x'] of [wide]. *)

val pp : Format.formatter -> t -> unit

val gen : t Windtrap.Gen.t
(** [gen] draws every widening of float16, bfloat16 and float32 to float32 or
    float64, every form, over 1, 2, 32, 37 and 65536 elements: one, a vector, a
    loop of vectors, one with a remainder and many. [pattern] is mostly [-0.],
    beside [0.], NaN, the infinities, [±1.] and [±2{^ -20}]. *)

val examples : t list
(** [examples] holds, for each widening and each use, [z < x'] over [-0.] at
    [z = 0.], [m] picking [z] where it holds, at 1 and 32 elements. *)

val laws : (module Nx.Devices) -> t list -> unit
(** [laws s cs] checks that each case's call, compiled on [s]'s first device,
    gives eager's bits on the host, the cases compiled as one program
    ({!Batch.each}). It covers [-0.] at each length, use and widening. *)
