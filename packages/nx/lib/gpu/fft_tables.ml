(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type bigbytes =
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

external roots_stub :
  f64:bool -> int -> start:int -> step:int -> count:int -> bigbytes
  = "nx_gpu_fft_roots"

external chirp_stub : f64:bool -> int -> bigbytes = "nx_gpu_fft_chirp"

external bluestein_stub : f64:bool -> n:int -> m:int -> bigbytes
  = "nx_gpu_fft_bluestein"

external rader_stub : f64:bool -> int -> bigbytes * bigbytes
  = "nx_gpu_fft_rader"

(* The stubs' bounds: a root's order below 2^51, the C's own, with room to
   spare under 2^53, where its indices stop being exact doubles; a chirp's
   roots are of order 2 n; a table's count below 2^51, so that its bytes
   fit an int. *)
let order_most = 1 lsl 51
let chirp_most = 1 lsl 50
let rader_most = 1 lsl 31

let smooth n =
  let rec strip n p = if n mod p = 0 then strip (n / p) p else n in
  n >= 1 && strip (strip (strip (strip n 2) 3) 5) 7 = 1

let is_prime n =
  let rec from d = d * d > n || (n mod d <> 0 && from (d + 1)) in
  n >= 2 && from 2

let roots ~f64 l ~start ~step ~count =
  (* start + (count - 1) step past max_int would wrap in the stub's
     64-bit sum. *)
  let wraps = count > 1 && step > 0 && count - 1 > (max_int - start) / step in
  if
    l < 1 || l >= order_most || start < 0 || step < 0 || count < 0
    || count >= order_most || wraps
  then
    invalid_arg
      (Printf.sprintf "Fft_tables.roots: order %d, start %d, step %d, count %d"
         l start step count);
  roots_stub ~f64 l ~start ~step ~count

let chirp ~f64 n =
  if n < 1 || n >= chirp_most then
    invalid_arg (Printf.sprintf "Fft_tables.chirp: %d points" n);
  chirp_stub ~f64 n

let bluestein ~f64 ~n ~m =
  if
    n < 2 || n >= chirp_most
    || m < (2 * n) - 2
    || m >= order_most
    || not (smooth m)
  then invalid_arg (Printf.sprintf "Fft_tables.bluestein: %d points at %d" n m);
  bluestein_stub ~f64 ~n ~m

let rader ~f64 n =
  if n >= rader_most || not (is_prime n && smooth (n - 1)) then
    invalid_arg (Printf.sprintf "Fft_tables.rader: %d" n);
  rader_stub ~f64 n
