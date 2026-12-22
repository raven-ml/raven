(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Divide.word against the division its doc states, for every unsigned 32-bit
   numerator, and outside its divisors' bounds. *)

open Windtrap

(* divide.mli: the word's m and s give [n / d] as (⌊n m / 2³²⌋ + n) >> s. ⌊n m /
   2³²⌋ in 63 bits, m in two halves of 16 bits. *)
let law_word (n, d) =
  let w = Nx_gpu.Divide.word d in
  let m = w land 0xffff_ffff and s = w lsr 32 in
  let hi = ((n * (m lsr 16)) + ((n * (m land 0xffff)) lsr 16)) lsr 16 in
  cover "a power of two" (d land (d - 1) = 0);
  cover "an odd divisor past 2^16" (d land 1 = 1 && d > 1 lsl 16);
  cover "the most numerator" (n = Divide_cases.most32);
  equal ~msg:(Printf.sprintf "%d / %d" n d) int (n / d) ((hi + n) lsr s)

(* The word of a divisor outside [1, 2³²) is 0. *)
let test_outside () =
  equal (list int) [ 0; 0; 0; 0 ]
    (List.map Nx_gpu.Divide.word [ min_int; -1; 0; 1 lsl 32 ])

let () =
  exit
    (run "Nx_gpu.Divide"
       [
         group "word"
           [
             prop ~count:500 "divides any unsigned 32-bit integer"
               Divide_cases.divisions law_word;
             test "is 0 outside [1, 2^32)" test_outside;
           ];
       ])
