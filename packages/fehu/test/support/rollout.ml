(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('o, 'a) policy = Nx.host Nx.Rng.key -> 'o -> 'a

let discrete n key _ =
  Nx.Rng.randint ~key
    (Nx.scalar_at (Nx.Rng.placement key) Nx.int64 (Int64.of_int n))

let torque ~low ~high key _ =
  let u = Nx.Rng.uniform_at (Nx.Rng.placement key) ~key Nx.float32 [| 1 |] in
  Nx.add_s (Nx.mul_s u (high -. low)) low

let start_keys ?limit (env : _ Fehu.Env.t) keys =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns (Fehu.Lane.ptree env))
    (Fehu.Lane.start ?limit env)
    keys

let start ?limit env ~lanes key =
  start_keys ?limit env (Nx.Rng.split_batch ~n:lanes key)

let transitions (env : _ Fehu.Env.t) =
  Fehu.Transition.ptree
    (Nx.Ptree.v (fun c o -> env.walk_observation c o))
    Nx.Ptree.tensor

let rows env policy ~steps lanes =
  let lane = Fehu.Lane.ptree env and tr = transitions env in
  let step l =
    let a = policy (Fehu.Lane.policy_key l) (Fehu.Lane.observation l) in
    Fehu.Lane.step env l a
  in
  Rune.scan lane Nx.Ptree.tensor tr
    (fun ls _ -> Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) step ls)
    ~init:lanes
    (Nx.zeros Nx.float32 [| steps; 1 |])

let compiled env policy ~steps =
  let lane = Fehu.Lane.ptree env in
  let f =
    Rune.jit
      Nx.Ptree.(lane @-> returns (pair lane (transitions env)))
      (rows env policy ~steps)
  in
  fun lanes ->
    Compiled.here ();
    f lanes

let lane desc i rows =
  let at = Nx.create Nx.int64 [| 1 |] [| Int64.of_int i |] in
  Nx.Ptree.map desc (fun _ a -> Nx.take ~axis:1 at a) rows
