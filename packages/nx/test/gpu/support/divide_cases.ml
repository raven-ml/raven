(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The divisions the laws of Nx_gpu.Divide.word and of the AMD kernels'
   NX_DIVIDE draw. *)

open Windtrap

let most32 = (1 lsl 32) - 1

(* Pairs (n, d) of an unsigned 32-bit numerator and a divisor for
   Nx_gpu.Divide.word. Divisors: 1, the most, powers of two and their
   neighbours, and any; numerators: 0, the most, a multiple of d and its
   neighbours, and any. *)
let divisions =
  let open Gen in
  let pp ppf (n, d) = Format.fprintf ppf "%d / %d" n d in
  with_pp pp
    (let* d =
       frequency
         [
           (1, constant 1);
           (1, constant most32);
           ( 3,
             let* k = int_range 1 31 in
             let+ off = int_range (-1) 1 in
             (1 lsl k) + off );
           (3, int_range 1 most32);
         ]
     in
     let+ n =
       frequency
         [
           (1, constant 0);
           (1, constant most32);
           ( 3,
             let* q = int_range 0 (most32 / d) in
             let+ off = int_range (-1) 1 in
             Int.max 0 (Int.min most32 ((q * d) + off)) );
           (3, int_range 0 most32);
         ]
     in
     (n, d))
