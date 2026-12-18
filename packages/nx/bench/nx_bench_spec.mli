(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Cases shared by the CUDA and AMD benches. Their [compare] commands print
    space-separated fields. Shapes use [x] and axes use commas. *)

open Nx_array.Dtype

val dname : any -> string
(** [dname dt] is the dtype's name. *)

val monoid_name : Nx_kernel.monoid -> string
(** [monoid_name m] names the reduction. *)

val ints : string -> int list -> string
(** [ints sep xs] joins the integers in [xs] with [sep]. *)

val dims : int array -> string
(** [dims shape] joins the extents of [shape] with [x]. *)

val layout_name : [ `K | `Free ] -> string
(** [layout_name l] is ["k"] for a contiguous contraction axis, ["f"] for a
    contiguous free axis. *)

val contract :
  any ->
  acc:any ->
  out:any ->
  batch:int ->
  m:int ->
  n:int ->
  k:int ->
  la:[ `K | `Free ] ->
  lb:[ `K | `Free ] ->
  string
(** [contract dt ~acc ~out ~batch ~m ~n ~k ~la ~lb] describes [batch] products
    of [m] by [k] and [n] by [k] operands of [dt], summed over [k] in [acc] and
    stored in [out]. The two layout letters form one field. *)

val reduce : any -> Nx_kernel.monoid -> int array -> axes:int list -> string
(** [reduce dt m shape ~axes] describes a reduction over [axes]. *)

val scan : any -> Nx_kernel.monoid -> int array -> axis:int -> string
(** [scan dt m shape ~axis] describes a scan along [axis]. *)

val loop : string -> any -> int array -> string
(** [loop op dt shape] describes the loop [op] on operands of [shape]. *)

val sort :
  any ->
  int array ->
  axis:int ->
  descending:bool ->
  k:int option ->
  range:int option ->
  string
(** [sort dt shape ~axis ~descending ~k ~range] describes a stable sort. Keeping
    all elements prints [-1] for [k]. [Some n] for [range] limits integers to
    [\[0, n)]. [None] prints [0] and draws integers over their full range,
    floats and complex parts in [\[-1, 1)]. *)

val unique : n:int -> w:int -> range:int option -> string
(** [unique ~n ~w ~range] describes numbering [n] rows of [w] int64 keys, with
    [range] as in {!sort}. *)

val move : string -> any -> string
(** [move op dt] describes the gather, scatter, assembly or fold [op]. *)

val fft : string -> any -> int array -> axes:int list -> string
(** [fft kind dt shape ~axes] gives the complex dtype. For [c2r], [shape] is the
    shape of the result. *)

val attention :
  any ->
  b:int ->
  hq:int ->
  hk:int ->
  tq:int ->
  tk:int ->
  d:int ->
  mask:string ->
  string
(** [attention dt ~b ~hq ~hk ~tq ~tk ~d ~mask] describes queries of shape
    [[b; hq; tq; d]] over keys and values of shape [[b; hk; tk; d]]. The
    [lengths] mask keeps [(i + 1) tk / b] keys for batch element [i]. *)

(** {1:matrices Matrix routines} *)

type routine = Lu | Qr | Chol | Solve | Eigh | Svd | Eig
type vectors = Values | Vectors | Complete

type matrix = private {
  routine : routine;
  vectors : vectors;
  dtype : any;
  b : int;
  m : int;
  n : int;
  k : int;
  name : string;
  spec : string;
  flops : float;
}
(** A batch of [b] matrices of [m] rows and [n] columns, [k = min m n]. For
    [Solve], [n] counts right-hand sides. [Values] omits the vectors from an
    eigendecomposition or SVD. [Complete] requests full singular vectors. [name]
    identifies the row, [spec] describes it for [compare] and [flops] counts
    real operations across the batch. *)

val matrices : matrix list
(** [matrices] are the cases shared by both comparisons. They use [Float32],
    [Float64], [Complex64] and [Complex128]. *)
