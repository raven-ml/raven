(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Programs that reduce rows and read the reductions along them, as norms and
    softmaxes do, which a compiler may compute in one kernel a row
    ({!Tolk.Heuristic.row}), and programs of the same parts it may not. *)

(** The type for programs, each over the rows of [x]. *)
type program =
  | Rms  (** {!Nx.rms_norm} with a scale. *)
  | Layer  (** [(x - mean x) / sqrt (var x + 1e-5)]. *)
  | Softmax
  | Log_softmax
  | L2  (** [x / sqrt (sum x²)]. *)
  | Top_softmax  (** The 4 greatest of a row's softmax, {!Nx.top_k}. *)
  | Argmax  (** {!Nx.argmax}, cast to the row's type. *)
  | Sum_dot  (** [sum (x * sum x)], a sum reading a sum. *)
  | Cumsum  (** {!Nx.cumsum} of a row's softmax, a reader in a loop. *)
  | Col_divide  (** [x] divided by the sums of its columns' magnitudes. *)
  | Gathered
      (** {!Nx.softmax} of the row read in reverse through positions passed as
          data, {!Nx.take}: a gather. *)

(** The type for float types. *)
type dtype = F : (float, 's) Nx.dtype -> dtype

type t = {
  program : program;
  dtype : dtype;
  rows : int;
  n : int;  (** A row's length. *)
  first : bool;
      (** Whether the rows run along the first axis, [x] being [[n; rows]], so
          that a row's elements lie [rows] apart; else [x] is [[rows; n]]. *)
  specials : bool;
      (** Whether a row holds a NaN, another [+inf], another [-0.]. *)
  seed : int;
}
(** The type for cases. *)

val pp : Format.formatter -> t -> unit

val lengths : int list
(** [lengths] is [1; 8; 16; 24; 32; 100; 2048; 2880; 4096; 4128; 8192]: one
    element, rows a thread holds, a multiple of 32 threads with up to 16
    elements each, of 4 lanes or 1, and lengths past them. *)

val fits : int -> bool
(** [fits n] is whether a row of [n] has a layout on a GPU of 32-thread SIMD
    groups and 256 threads a row ({!Tolk.Heuristic.row}): [n <= 16], or [t]
    threads of up to 16 elements each, [t] a multiple of 32 of at most 256
    dividing [n]. *)

val reduces : program -> bool
(** [reduces p] is whether [p]'s rows' reductions are each read in one kernel
    that a fitting row's layout computes once a row: every program but
    {!Top_softmax}, whose selection is no reduction, {!Cumsum} and
    {!Col_divide}. *)

val gen : t Windtrap.Gen.t
(** [gen] draws each program, float type, [1], [4] or [512] rows, a length of
    {!lengths}, rows along either axis, with and without special values. *)

val examples : t list
(** [examples] holds each program in float32 at each fitting length of 2048,
    2880 and 8, rows along the last axis with special values, and in float16 and
    bfloat16 at 2048. *)

val apply :
  t ->
  (float, 's) Nx.dtype ->
  'd Nx.Placement.t ->
  (float, 's, 'd) Nx.t ->
  (float, 's, 'd) Nx.t
(** [apply c dt on] is [c]'s program over rows of type [dt], with its scale or
    gather positions already at [on]. *)

val input : t -> (float, Bigarray.float32_elt, Nx.host) Nx.t
(** [input c] is [c]'s [x] in float32: normal draws, with [c.specials] a NaN in
    the first row, [+inf] in the second and [-0.] in the third. *)

val law : (module Nx.Devices) -> t -> unit
(** [law s c] checks that [c]'s program, compiled on [s]'s first device, gives
    eager's values on the host: NaN, infinities and integers exactly, and others
    within a tolerance of the largest finite magnitude among eager's values:
    [1e-6] in float32, [1e-12] in float64, [2e-3] in float16 and [1e-2] in
    bfloat16, whose unit in the last place reaches [7.8e-3], for the roundings
    outside sums. Each side adds a sum in an order of its own, within
    [γ(β(t)) Σ|x|] of the exact one for [t] terms (rune.mli, Reductions), so
    the tolerance adds twice that bound, [u] the accumulator's; {!Cumsum}'s
    adds twice rune.mli's bound of [Nx.cumsum], [γ(n - 1) Σ|x|], more, since
    eager keeps one running sum over the row and a kernel may not. *)
