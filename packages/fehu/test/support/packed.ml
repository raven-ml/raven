(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let field name c (Nx.P a) =
  Nx.P (Nx.Ptree.Walk.field c name Nx.Ptree.Walk.tensor a)

let ptree name = Nx.Ptree.v (fun c x -> field name c x)
