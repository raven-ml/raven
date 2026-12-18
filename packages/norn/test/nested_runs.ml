(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Runs of nested sampling on the evidence models, shared by its suites. *)

open Evidence_models

let t = Nx.Ptree.tensor

(* Every run here converges within 44 steps, and every run of a model other than
   the ten-dimensional Gaussian within 36; the dead buffer's size, a multiple of
   the budget, sets the cost of the errors. *)
let budget = 50

(* [nest ?budget m live k] is a run on [m] from [live] prior draws: the run's
   key is [Nx.Rng.fold_in k 0] and the draws' [Nx.Rng.fold_in k 1]. *)
let nest ?(budget = budget) m live k =
  Norn.Nested.run t ~budget ~prior:m.prior ~likelihood:m.likelihood
    (Nx.Rng.fold_in k 0)
    (m.draw (Nx.Rng.fold_in k 1) live)
