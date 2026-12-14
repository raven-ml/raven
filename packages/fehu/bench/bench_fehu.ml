(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Each row backs a measured number of a guide page, in the section that
   names the row:

   | row                                  | page, section                  |
   |--------------------------------------|--------------------------------|
   | cartpole/eager-1                     | 01-rollouts, What a step costs |
   | cartpole/vmap-64                     | 01-rollouts, What a step costs |
   | cartpole/jit-scan-128x64             | 01-rollouts, What a step costs |
   | return/lambda-128x4096               | 02-learning, Costs             |
   | replay/uniform-1K, replay/uniform-1M | 02-learning, Costs             |
   | replay/weighted-1M                   | 02-learning, Costs             |
   | pool/step-16                         | 05-pools, Costs                |

   The pages are under doc/. The two uniform rows also back
   Fehu.Replay.uniform's sentence that it makes one Nx.Rng.randint over [n],
   so its cost does not grow with the capacity. The CartPole rows step a
   uniform random policy: one lane eagerly; 64 lanes under Rune.vmap; and 64
   lanes for 128 steps as one compiled call of a scan of the vmapped step. A
   row is deleted with the number it backs. *)

module Cart_pole = Fehu_envs.Cart_pole

let env = Cart_pole.env
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor

let synced s x =
  Nx.Ptree.fold s (fun _ a () -> Nx.sync a) x ();
  x

let act l =
  let k = Fehu.Lane.policy_key l in
  let a = Nx.Rng.randint ~key:k (Nx.scalar_at (Nx.Rng.placement k) Nx.int64 2L) in
  Fehu.Lane.step env l a

let start n =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit:500 env)
    (Nx.Rng.split_batch ~n (Nx.Rng.key 0))

let step_lanes ls = Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) act ls

let rollout =
  Rune.jit
    Nx.Ptree.(lane @-> tensor @-> returns (pair lane tr))
    (fun ls ticks ->
      Rune.scan lane Nx.Ptree.tensor tr (fun ls _ -> step_lanes ls) ~init:ls ticks)

let eager_1 () =
  Thumper.bench_with_setup "eager-1"
    ~setup:(fun () -> ref (synced lane (Fehu.Lane.start ~limit:500 env (Nx.Rng.key 0))))
    (fun l ->
      let l', t = act !l in
      l := synced lane l';
      synced tr t)

let vmap_64 () =
  Thumper.bench_with_setup "vmap-64"
    ~setup:(fun () -> ref (synced lane (start 64)))
    (fun ls ->
      let ls', t = step_lanes !ls in
      ls := synced lane ls';
      synced tr t)

let jit_scan_128x64 () =
  let ticks = Nx.zeros Nx.float32 [| 128; 1 |] in
  Thumper.bench_with_setup "jit-scan-128x64"
    ~setup:(fun () ->
      let ls = ref (synced lane (start 64)) in
      let ls', _ = rollout !ls ticks in
      ls := synced lane ls';
      ls)
    (fun ls ->
      let ls', t = rollout !ls ticks in
      ls := synced lane ls';
      synced tr t)

(* λ-returns of 4096 lanes of 128 rows, compiled. *)
let lambda_128x4096 () =
  let shape = [| 128; 4096 |] in
  let key i = Nx.Rng.fold_in (Nx.Rng.key 1) i in
  let reward = Nx.Rng.uniform ~key:(key 0) Nx.float32 shape in
  let last = Nx.less_s (Nx.Rng.uniform ~key:(key 1) Nx.float32 shape) 0.02 in
  let discount = Nx.cast Nx.float32 (Nx.logical_not last) in
  let next_value = Nx.Rng.uniform ~key:(key 2) Nx.float32 shape in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
      (fun reward discount last next_value ->
        Fehu.Return.lambda ~gamma:0.99 ~lambda:0.95 ~reward ~discount ~last
          ~next_value)
  in
  Thumper.bench_with_setup "lambda-128x4096"
    ~setup:(fun () -> ignore (Nx.sync (f reward discount last next_value)))
    (fun () ->
      let g = f reward discount last next_value in
      Nx.sync g;
      g)

(* A full ring of [capacity] slots of 8 lanes, holding float32 rows. *)
let full_ring capacity =
  let t = Nx.Ptree.tensor in
  let r = Fehu.Replay.empty t ~capacity ~like:(Nx.zeros Nx.float32 [| 8; 4 |]) in
  fst (Fehu.Replay.add t (Nx.ones Nx.float32 [| capacity; 8; 4 |]) r)

let ring = Fehu.Replay.ptree Nx.Ptree.tensor

(* 256 starts of windows of 3 rows, drawn uniformly among 2¹⁰ or 2²⁰. *)
let uniform name capacity =
  let f =
    Rune.jit
      Nx.Ptree.(Nx.Rng.ptree @-> ring @-> returns tensor)
      (fun key r -> Fehu.Replay.uniform key ~window:3 ~n:256 r)
  in
  Thumper.bench_with_setup name
    ~setup:(fun () ->
      let r = full_ring capacity in
      ignore (Nx.sync (f (Nx.Rng.key 0) r));
      r)
    (fun r ->
      let s = f (Nx.Rng.key 2) r in
      Nx.sync s;
      s)

(* 256 starts drawn ∝ a weight, among 2²⁰. *)
let weighted_1m () =
  let n = 1 lsl 20 in
  let w = Nx.Rng.uniform ~key:(Nx.Rng.key 3) Nx.float64 [| n |] in
  let f =
    Rune.jit
      Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor)
      (fun key w ->
        let u = Nx.Rng.uniform_at (Nx.Rng.placement key) ~key Nx.float64 [| 256 |] in
        Nx.inverse_cdf w u)
  in
  Thumper.bench_with_setup "weighted-1M"
    ~setup:(fun () -> ignore (Nx.sync (f (Nx.Rng.key 0) w)))
    (fun () ->
      let s = f (Nx.Rng.key 4) w in
      Nx.sync s;
      s)

(* A step of 16 simulators that cost nothing: the pool's own work. One lane
   in 16 ends at each step. *)
let pool_16 () =
  let lanes = 16 in
  let o = Nx.zeros Nx.float32 [| lanes; 4 |] in
  let reward = Nx.ones Nx.float32 [| lanes |] in
  let never = Nx.zeros Nx.bool [| lanes |] in
  let ends = Array.init lanes (fun k -> Nx.init Nx.bool [| lanes |] (fun i -> i.(0) = k)) in
  let tick = ref 0 in
  let binding =
    {
      Fehu.Pool.lanes;
      walk_observation = Nx.Ptree.Walk.tensor;
      reset = (fun _ _ -> o);
      step =
        (fun _ ->
          incr tick;
          (~observation:o, ~reward, ~terminated:ends.(!tick mod lanes), ~truncated:never));
      close = ignore;
    }
  in
  let a = Nx.zeros Nx.int64 [| lanes |] in
  Thumper.bench_with_setup "step-16"
    ~setup:(fun () -> Fehu.Pool.start ~limit:500 binding (Nx.Rng.key 0))
    (fun pool -> synced tr (Fehu.Pool.step pool a))

let () =
  Thumper.run "fehu"
    [
      Thumper.group "cartpole" [ eager_1 (); vmap_64 (); jit_scan_128x64 () ];
      Thumper.group "return" [ lambda_128x4096 () ];
      Thumper.group "replay"
        [ uniform "uniform-1K" (1 lsl 7); uniform "uniform-1M" (1 lsl 17); weighted_1m () ];
      Thumper.group "pool" [ pool_16 () ];
    ]
  |> exit
