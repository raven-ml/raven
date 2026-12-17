(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Selections between a zero, or another constant, and a float widened, or a
    product of floats widened, by a comparison of the two that other values may
    read too. Widening, multiplying, comparing, selecting and narrowing are
    exact (rune.mli's Numerics), so a compiled call gives eager's bits, a zero's
    sign included: [Nx.where (Nx.less z x') z x'] is [-0.] at [x' = -0.] and
    [z = 0.]. *)

(** The type for comparisons: {!Nx.less}, {!Nx.less_equal}, {!Nx.equal} and
    {!Nx.not_equal}. *)
type cmp = Lt | Le | Eq | Ne

(** The type for the values that read the comparison [p] and the selection
    [m = Nx.where p s z] or [Nx.where p z s]: [m] alone; [m] and [p], an output
    of its own; [m] and the selection [Nx.where p s 1.] beside it;
    [Nx.where p s m]; and [Nx.mul m (Nx.where p s 1.)]. *)
type use = Alone | Flagged | Beside | Nested | Product

(** The type for the value [s] compared and selected: [x'] itself, the product
    [x' * y'] of [x'] and [y'], [x'] reversed, or [y' * y']. *)
type operand = Widened | Times | Square

type t =
  | Case : {
      narrow : (float, 'a) Nx.dtype;
      wide : (float, 'b) Nx.dtype;  (** Wider than [narrow]. *)
      z : float;  (** A zero or one of [±1.] and [±infinity]. *)
      operand : operand;
      cmp : cmp;
      zero_first : bool;  (** [p] compares [z] with [s], else [s] with [z]. *)
      value_first : bool;  (** [m] is [Nx.where p s z], else [... z s]. *)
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
    float64, every operand, constant and form, over 1, 2, 32, 37 and 65536
    elements: one, a vector, a loop of vectors, one with a remainder and many.
    [pattern] is mostly [-0.], beside [0.], NaN, the infinities, [±1.] and
    [±2{^ -20}]. *)

val examples : t list
(** [examples] holds, for each widening, at 1 and 32 elements: for each use,
    [z < x'] over [-0.] at [z = 0.], [m] picking [z] where it holds; and for
    each product [s], alone, [z < s ? s : z] at [z = -0.] and [s < z ? s : z] at
    [z = 0.], over [-0.] and [0.]; and for float16 through float32 and float32
    through float64, at 1 and 32 elements, [x' * y'] compared with each of [±1.]
    and [±infinity] in each order, alone, each arm first, over NaN. A widening
    from float16 to float32 selects [-0.] at every other length of {!gen}. *)

val laws : float64:bool -> (module Nx.Devices) -> t list -> unit
(** [laws ~float64 s cs] checks that each case's call, compiled on [s]'s first
    device, gives eager's bits on the host, the cases compiled as one program
    ({!Batch.each}). It covers [-0.] at each length, use, widening and operand,
    and a NaN compared with each of [±1.] and [±infinity]. With [float64:false]
    it excludes widenings to float64 from both the calls and their coverage. *)
