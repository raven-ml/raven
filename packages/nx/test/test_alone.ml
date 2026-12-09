(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rows alone: at fixed shapes, the first row of a batch through each operation
   a decoder runs has the same bits on nx.cpu whatever the other rows hold. *)

open Windtrap

let () =
  exit
  @@ run "Nx alone"
       [
         group "the first row of a batch, whatever the other rows hold"
           (Nx_rows_support.tests
              { compile = (fun _ f -> f) }
              (fun () -> (module Nx.Host)));
       ]
