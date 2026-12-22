(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The tables of the Fourier transforms of [nx.cuda] and [nx.amd]: roots of
    unity, Bluestein's chirp and kernel, and Rader's kernel and logarithms.

    A table is a run of complex numbers, real part first, in the host's byte
    order: two [float32] a number, 8 bytes, or with [~f64:true] two [float]s,
    16 bytes. [w_l = e{^-2πi/l}] is the forward transform's root of order [l].
    Every table is the forward transform's.

    Each number is computed in double-double arithmetic, a value [hi + lo] of
    two [float]s, from IEEE additions, multiplications and divisions alone, so
    its bits are the same on every host: no libm function enters a table. A
    root is the sine and cosine of its angle by their series, the angle taken
    within an eighth of a turn by exact integer steps, so that the roots at
    multiples of [l / 4] are exactly [±1] and [±i]; a long table's roots are
    products of two such roots, and a kernel is an FFT of such numbers. A
    root and a chirp's number are within a few [2{^-100}] relative of their
    exact values; a kernel's number, whose error grows with the FFT's depth,
    within a few [2{^-100} log2 m] of the kernel's 2-norm. Each is then rounded
    once: a [float] part is [hi], and a [float32] part the nearest [float32] to
    [hi], or where [hi] lies halfway between two, the one on [lo]'s side, the
    even one where [lo] is zero.

    A table's bytes lie outside the OCaml heap. The chirp and the kernels are
    computed with the runtime released.

    Each function raises [Out_of_memory] if the host has no memory for its
    table, and [Invalid_argument] if its arguments are outside the bounds it
    states. *)

type bigbytes =
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
(** The type for a table's bytes. *)

val roots : f64:bool -> int -> start:int -> step:int -> count:int -> bigbytes
(** [roots ~f64 l ~start ~step ~count] is the [count] roots
    [w_l{^start + i step}], [i < count], for [0 < l < 2{^51}], nonnegative
    [start] and [step], [0 <= count < 2{^51}], and
    [start + (count - 1) step <= max_int].
    [start] and [step] may pass [l]. *)

val chirp : f64:bool -> int -> bigbytes
(** [chirp ~f64 n] is Bluestein's chirp of [n] points,
    [c_j = e{^-πi j² / n} = w_2n{^j² mod 2n}], [j < n], for [0 < n < 2{^50}].
*)

val bluestein : f64:bool -> n:int -> m:int -> bigbytes
(** [bluestein ~f64 ~n ~m] is Bluestein's kernel for [n] points convolved at
    [m]: the [m] numbers [B_k = (1 / m) Σ_j b_j w_m{^jk}],
    [b_j = b_(m-j) = conj c_j] for [j < n], {!chirp}'s, and [b_j = 0] between,
    for [2 <= n < 2{^50}] and [2 n - 2 <= m < 2{^51}] with no prime factor
    past 7. At [m = 2 n - 2] the two ends meet: [m - (n - 1) = n - 1], so
    both define [b_(n-1)], alike. *)

val rader : f64:bool -> int -> bigbytes * bigbytes
(** [rader ~f64 n] is [(kernel, logs)], Rader's tables for a prime [n < 2{^31}]
    whose [m = n - 1] has no prime factor past 7, [g] the least primitive root
    of [n]: the [m] numbers [B_k = (1 / m) Σ_s w_n{^g{^-s} mod n} w_m{^sk}],
    and the [n] [int32] logarithms [logs.(g{^s} mod n) = s], [s < m], in the
    host's byte order, entry 0 zero. *)
