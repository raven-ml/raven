(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let check ~env ~actions a =
  Nx.check Nx.Ptree.tensor
    Nx.(logical_and (greater_equal_s a 0L) (less_s a (Int64.of_int actions)))
    a
    (fun _ a ->
      Invalid_argument
        (Printf.sprintf "Fehu_envs.%s: action %Ld, not in [0, %d)" env
           (Nx.item [] a) actions))
