(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Functions nx composes from kinds and exact operations, compiled by Rune.jit
   on the host, give eager's bits, in rune.mli's order: a function of one or two
   operands at the narrow floats' codes (Kinds.narrow), and every one over drawn
   operands (Kinds), one program per dtype for every case. *)

open Windtrap
open Rune_support

let law k =
  prop ~count:12
    ~examples:[ Kinds.example k ]
    (Kinds.name k ^ " gives eager's bits")
    (Kinds.gen k)
    (Kinds.law (module Nx.Host) ~f64:true k)

(* A test per narrow float, each compiling a program of its own: a composed
   kind's five programs compiled in one test can exceed a slow host's
   per-test limit. *)
let narrow k =
  List.map
    (fun n ->
      test
        (Kinds.name k ^ " of every " ^ Kinds.narrow_name n
       ^ " gives eager's bits")
        (fun () -> Kinds.narrow (module Nx.Host) k n))
    Kinds.narrows

let unary =
  Kinds.
    [
      asinh;
      sinc;
      acosh;
      atanh;
      rsqrt;
      erfc;
      erfinv;
      ndtr;
      log_ndtr;
      ndtri;
      logit_ndtr;
      logit_ndtri;
      lgamma;
      digamma;
      i0e;
      i1e;
    ]

let binary =
  Kinds.
    [
      hypot;
      lbeta;
      gammainc;
      gammaincc;
      log_gammainc;
      log_gammaincc;
      gammaincinv;
      gammainccinv;
      logit_gammainc;
      logit_gammaincinv;
    ]

let ternary =
  Kinds.
    [
      betainc;
      betaincc;
      log_betainc;
      log_betaincc;
      betaincinv;
      betainccinv;
      logit_betainc;
      logit_betaincinv;
    ]

let () =
  exit
    (run "Rune.jit composed functions"
       [
         group "narrow floats" (List.concat_map narrow (unary @ binary));
         group "composed" (List.map law (unary @ binary @ ternary));
       ])
