(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('f, 'd) t = {
  lp : (float, 'f, 'd) Nx.t;
  acceptance : (float, 'f, 'd) Nx.t;
  step_size : (float, 'f, 'd) Nx.t;
  n_steps : 'd Nx.int32_t;
  diverging : 'd Nx.bool_t;
  saturated : 'd Nx.bool_t;
  energy : (float, 'f, 'd) Nx.t;
}

type ('f, 'd) stats = ('f, 'd) t

(* The dtype only fixes ['f]: a structure built by an application is not
   polymorphic. *)
let ptree (type f) (_ : (float, f) Nx.dtype) : ((f, 'd) t, 'd) Nx.Ptree.t =
  Nx.Ptree.(
    record (fun (r : ((f, 'd) stats, _) parts) ->
        let lp = part r "lp" tensor (fun s -> s.lp) in
        let acceptance = part r "acceptance" tensor (fun s -> s.acceptance) in
        let step_size = part r "step_size" tensor (fun s -> s.step_size) in
        let n_steps = part r "n_steps" tensor (fun s -> s.n_steps) in
        let diverging = part r "diverging" tensor (fun s -> s.diverging) in
        let saturated = part r "saturated" tensor (fun s -> s.saturated) in
        let energy = part r "energy" tensor (fun s -> s.energy) in
        { lp; acceptance; step_size; n_steps; diverging; saturated; energy }))
