(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('s, 'o, 'a, 'd) t = {
  reset : 'd Nx.Rng.key -> state:'s * observation:'o;
  step :
    'd Nx.Rng.key ->
    's ->
    'a ->
    state:'s * observation:'o * reward:'d Nx.float32_t * terminated:'d Nx.bool_t;
  walk_state : 'p 'q. ('p, 'q, 'd, 'd) Nx.Ptree.Walk.cursor -> 's -> 's;
  walk_observation : 'p 'q. ('p, 'q, 'd, 'd) Nx.Ptree.Walk.cursor -> 'o -> 'o;
}
