(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Fehu_envs

(* The models are Gymnasium's equations in float64 for the three control
   tasks, and the doc's rules for the two walks. A step's state is checked
   against the model; its termination is the doc's predicate of the state the
   step returned, at float32 thresholds, since the model's float64 state may
   fall on the other side of a threshold. Resets are checked over 256 keys
   against their bounds, each reached. *)

let key = Nx.Rng.key 0
let f32 x = Nx.scalar Nx.float32 x
let i64 x = Nx.scalar Nx.int64 (Int64.of_int x)
let item a = Nx.item [] a

(* [x] rounded to float32, as [f32] stores it. *)
let r32 x = Int32.float_of_bits (Int32.bits_of_float x)

let close = float_rel ~rel:1e-5 ~abs:1e-6

(* An observation as its shape and its elements. *)
let observed o = (Nx.shape o, Nx.to_array o)
let observation w = pair (array int) (array w)

(* Floats equal as numbers: [0.] and [-0.] alike. *)
let number = Testable.make ~pp:(Testable.pp float_exact) ~equal:Float.equal

(* Inputs on either side of [±t] as often as between them. *)
let around t =
  Gen.frequency
    [
      (1, Gen.float_range (t -. 0.1) (t +. 0.1));
      (1, Gen.float_range (-.t -. 0.1) (-.t +. 0.1));
      (2, Gen.float_range (-.t -. 0.1) (t +. 0.1));
    ]

(* 256 resets, one per key of a batch, as lanes start. *)
let resets (env : _ Fehu.Env.t) =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns (pair (v env.walk_state) tensor))
    (fun k ->
      let ~state, ~observation = env.reset k in
      (state, observation))
    (Nx.Rng.split_batch ~n:256 (Nx.Rng.key 3))

(* The elements of [part] lie in [[low, high]], and come within [reach] of
   each end. *)
let spans ~name ~low ~high ~reach part =
  let xs = Nx.to_array part in
  let least = Array.fold_left Float.min Float.infinity xs in
  let most = Array.fold_left Float.max Float.neg_infinity xs in
  at_least float_exact ~msg:(name ^ ", least") ~than:low least;
  at_most float_exact ~msg:(name ^ ", greatest") ~than:high most;
  at_most float_exact
    ~msg:(name ^ ", least reaches its end")
    ~than:(low +. reach) least;
  at_least float_exact
    ~msg:(name ^ ", greatest reaches its end")
    ~than:(high -. reach) most

(* Cart_pole *)

let twelve_degrees = 12. *. 2. *. Float.pi /. 360.

(* Gymnasium's CartPole-v1 step. *)
let cart_pole_model (x, dx, th, dth) a =
  let force = if a = 1 then 10. else -10. in
  let c = cos th and s = sin th in
  let temp = (force +. (0.05 *. dth *. dth *. s)) /. 1.1 in
  let thacc =
    ((9.8 *. s) -. (c *. temp))
    /. (0.5 *. ((4. /. 3.) -. (0.1 *. c *. c /. 1.1)))
  in
  let xacc = temp -. (0.05 *. thacc *. c /. 1.1) in
  [|
    x +. (0.02 *. dx);
    dx +. (0.02 *. xacc);
    th +. (0.02 *. dth);
    dth +. (0.02 *. thacc);
  |]

(* A position, or an angle, near [±t]; one in four lands within 1e-6 of [±t]
   after a step at [speed]. *)
let near t ~speed =
  let landing =
    let open Gen in
    let+ side = bool and+ off = float_range (-1e-6) 1e-6 in
    (if side then t else -.t) +. off -. (0.02 *. speed)
  in
  Gen.frequency [ (3, around t); (1, landing) ]

let cart_pole_case =
  let pp ppf ((x, dx, th, dth), a) =
    Format.fprintf ppf "x = %.9g, dx = %.9g, th = %.9g, dth = %.9g, action %d"
      x dx th dth a
  in
  Gen.with_pp pp
  @@
  let open Gen in
  let small = float_range (-0.2) 0.2 in
  let* dx, dth = pair small small in
  let+ x = near 2.4 ~speed:dx
  and+ th = near twelve_degrees ~speed:dth
  and+ a = int_range 0 1 in
  ((r32 x, r32 dx, r32 th, r32 dth), a)

let steps_as_cart_pole ((x, dx, th, dth), a) =
  let s = { Cart_pole.x = f32 x; dx = f32 dx; th = f32 th; dth = f32 dth } in
  let ~state, ~observation:o, ~reward, ~terminated =
    Cart_pole.env.step key s (i64 a)
  in
  let expected = cart_pole_model (x, dx, th, dth) a in
  let got = Array.map item [| state.x; state.dx; state.th; state.dth |] in
  let left = Float.abs got.(0) > r32 2.4 in
  let tilted = Float.abs got.(2) > r32 twelve_degrees in
  cover "stood" (not (left || tilted));
  cover "only the cart left" (left && not tilted);
  cover "only the pole tilted" (tilted && not left);
  cover "a state within 1e-5 of a threshold"
    (Float.abs (Float.abs expected.(0) -. 2.4) < 1e-5
    || Float.abs (Float.abs expected.(2) -. twelve_degrees) < 1e-5);
  equal (array close) expected got;
  equal (observation float_exact) ([| 4 |], got) (observed o);
  equal float_exact 1. (item reward);
  equal bool (left || tilted) (item terminated)

let resets_cart_pole () =
  let s, o = resets Cart_pole.env in
  let parts = [ ("x", s.x); ("dx", s.dx); ("th", s.th); ("dth", s.dth) ] in
  List.iter
    (fun (name, part) ->
      spans ~name ~low:(r32 (-0.05)) ~high:(r32 0.05) ~reach:0.01 part)
    parts;
  let lanes =
    Array.init 256 (fun i -> List.map (fun (_, p) -> Nx.item [ i ] p) parts)
  in
  equal (observation float_exact)
    ([| 256; 4 |], Array.concat (Array.to_list (Array.map Array.of_list lanes)))
    (observed o)

let cart_pole =
  group "Cart_pole"
    [
      prop ~count:300
        "steps as Gymnasium's CartPole-v1, terminating outside ±2.4 or past 12°"
        cart_pole_case steps_as_cart_pole;
      test "resets each part within [-0.05, 0.05), observed as [x; dx; th; dth]"
        resets_cart_pole;
    ]

(* Mountain_car *)

type mountain_car = {
  next : float * float;
  speed_clipped : bool;
  at_right_end : bool;
  stopped : bool;
}

(* Gymnasium's MountainCar-v0 step. *)
let mountain_car_model (p, v) a =
  let v = v +. (Float.of_int (a - 1) *. 0.001) -. (0.0025 *. cos (3. *. p)) in
  let speed_clipped = Float.abs v > 0.07 in
  let v = Float.max (-0.07) (Float.min v 0.07) in
  let at_right_end = p +. v > 0.6 in
  let p = Float.max (-1.2) (Float.min (p +. v) 0.6) in
  let stopped = p <= -1.2 && v < 0. in
  let v = if stopped then 0. else v in
  { next = (p, v); speed_clipped; at_right_end; stopped }

(* Positions and velocities anywhere in their ranges, and near the goal, the
   left wall, the right end and the speed limits as often. *)
let mountain_car_case =
  let pp ppf ((p, v), a) =
    Format.fprintf ppf "position = %.9g, velocity = %.9g, action %d" p v a
  in
  Gen.with_pp pp
  @@
  let open Gen in
  let position =
    frequency
      [
        (3, float_range (-1.2) 0.6);
        (1, float_range 0.4 0.6);
        (1, float_range 0.55 0.6);
        (1, float_range (-1.2) (-1.1));
      ]
  in
  let velocity =
    frequency
      [
        (2, float_range (-0.07) 0.07);
        (1, float_range 0.065 0.07);
        (1, float_range (-0.07) (-0.065));
      ]
  in
  let+ p = position and+ v = velocity and+ a = int_range 0 2 in
  ((r32 p, r32 v), a)

let steps_as_mountain_car ((p, v), a) =
  let s = { Mountain_car.position = f32 p; velocity = f32 v } in
  let ~state, ~observation:o, ~reward, ~terminated =
    Mountain_car.env.step key s (i64 a)
  in
  let m = mountain_car_model (p, v) a in
  let p' = item state.position and v' = item state.velocity in
  let goal = p' >= 0.5 && v' >= 0. in
  cover "reached the goal" goal;
  cover "stopped at the left wall" m.stopped;
  cover "the speed clipped" m.speed_clipped;
  cover "the position clipped at 0.6" m.at_right_end;
  equal (pair close close) m.next (p', v');
  equal (observation float_exact) ([| 2 |], [| p'; v' |]) (observed o);
  equal float_exact (-1.) (item reward);
  equal bool goal (item terminated)

let resets_mountain_car () =
  let s, o = resets Mountain_car.env in
  spans ~name:"position" ~low:(r32 (-0.6)) ~high:(r32 (-0.4)) ~reach:0.02
    s.position;
  equal (array float_exact) (Array.make 256 0.) (Nx.to_array s.velocity);
  let lanes = Array.map (fun p -> [| p; 0. |]) (Nx.to_array s.position) in
  equal (observation float_exact)
    ([| 256; 2 |], Array.concat (Array.to_list lanes))
    (observed o)

let mountain_car =
  group "Mountain_car"
    [
      prop ~count:300
        "steps as Gymnasium's MountainCar-v0, terminating at 0.5 with \
         velocity ≥ 0"
        mountain_car_case steps_as_mountain_car;
      test "resets its position within [-0.6, -0.4), at rest"
        resets_mountain_car;
    ]

(* Grid_world *)

(* The doc's rules: a cell is row · 5 + column; a move off the grid or into
   cell 12 stays put; the goal, cell 24, pays 10 and terminates. *)
let grid_world_model cell a =
  let r = cell / 5 and c = cell mod 5 in
  let r', c' =
    match a with
    | 0 -> (r - 1, c)
    | 1 -> (r + 1, c)
    | 2 -> (r, c - 1)
    | _ -> (r, c + 1)
  in
  let free = r' >= 0 && r' < 5 && c' >= 0 && c' < 5 && (r', c') <> (2, 2) in
  let cell' = Int64.of_int (if free then (r' * 5) + c' else cell) in
  (cell', cell', (if cell' = 24L then 10. else -1.), cell' = 24L)

(* Every move from a cell an episode can be in: not the wall, and not the
   goal, a terminal state. *)
let grid_moves =
  List.concat_map
    (fun cell -> List.init 4 (fun a -> (cell, a)))
    (List.filter (fun c -> c <> 12 && c <> 24) (List.init 25 Fun.id))

let moves_on_the_grid (cell, a) =
  let ~state, ~observation, ~reward, ~terminated =
    Grid_world.env.step key (i64 cell) (i64 a)
  in
  equal
    (quad int64 int64 float_exact bool)
    (grid_world_model cell a)
    (item state, item observation, item reward, item terminated)

let resets_grid_world () =
  let s, o = resets Grid_world.env in
  equal (array int64) (Array.make 256 0L) (Nx.to_array s);
  equal (array int64) (Array.make 256 0L) (Nx.to_array o)

let grid_world =
  group "Grid_world"
    [
      cases
        ~id:(fun (c, a) -> Printf.sprintf "cell %d, action %d" c a)
        "moves on the grid around the wall, paying 10 at the goal and -1 \
         elsewhere"
        grid_moves moves_on_the_grid;
      test "starts in cell 0" resets_grid_world;
    ]

(* Random_walk *)

let walks =
  List.concat_map (fun x -> [ (x, 0); (x, 1) ]) (List.init 21 (fun i -> i - 10))

let moves_by_one (x, a) =
  let ~state, ~observation:o, ~reward, ~terminated =
    Random_walk.env.step key (f32 (Float.of_int x)) (i64 a)
  in
  let x' =
    Float.of_int (Int.max (-10) (Int.min 10 (if a = 1 then x + 1 else x - 1)))
  in
  equal
    (quad number (observation number) number bool)
    (x', ([| 1 |], [| x' |]), -.Float.abs x', Float.abs x' >= 10.)
    (item state, observed o, item reward, item terminated)

let resets_random_walk () =
  let s, o = resets Random_walk.env in
  equal (array number) (Array.make 256 0.) (Nx.to_array s);
  equal (observation number) ([| 256; 1 |], Array.make 256 0.) (observed o)

let random_walk =
  group "Random_walk"
    [
      cases
        ~id:(fun (x, a) -> Printf.sprintf "position %d, action %d" x a)
        "moves by one within ±10, paying minus the distance and ending at \
         either end"
        walks moves_by_one;
      test "starts at 0, observed as [0]" resets_random_walk;
    ]

(* Pendulum *)

(* θ wrapped to [-π, π), as Python's floored modulo wraps it. *)
let wrap th =
  let turn = 2. *. Float.pi in
  let m = Float.rem (th +. Float.pi) turn in
  (if m < 0. then m +. turn else m) -. Float.pi

let clamp m x = Float.max (-.m) (Float.min x m)

type pendulum = {
  next : float * float;
  seen : float array;
  reward : float;
  speed_clipped : bool;
}

(* Gymnasium's Pendulum-v1 step. *)
let pendulum_model (th, dth) torque =
  let u = clamp 2. torque in
  let cost = (wrap th ** 2.) +. (0.1 *. (dth ** 2.)) +. (0.001 *. (u ** 2.)) in
  let dth' = dth +. (((15. *. sin th) +. (3. *. u)) *. 0.05) in
  let speed_clipped = Float.abs dth' > 8. in
  let dth' = clamp 8. dth' in
  let th' = th +. (0.05 *. dth') in
  {
    next = (th', dth');
    seen = [| cos th'; sin th'; dth' |];
    reward = -.cost;
    speed_clipped;
  }

let pendulum_case =
  let pp ppf ((th, dth), torque) =
    Format.fprintf ppf "angle = %.9g, speed = %.9g, torque %.9g" th dth torque
  in
  Gen.with_pp pp
  @@
  let open Gen in
  let speed =
    frequency
      [
        (2, float_range (-8.) 8.);
        (1, float_range 7. 8.);
        (1, float_range (-8.) (-7.));
      ]
  in
  let+ th = float_range (-3. *. Float.pi) (3. *. Float.pi)
  and+ dth = speed
  and+ torque = float_range (-4.) 4. in
  ((r32 th, r32 dth), r32 torque)

let steps_as_pendulum ((th, dth), torque) =
  let s = { Pendulum.angle = f32 th; speed = f32 dth } in
  let ~state, ~observation:o, ~reward, ~terminated =
    Pendulum.env.step key s (Nx.create Nx.float32 [| 1 |] [| torque |])
  in
  let m = pendulum_model (th, dth) torque in
  (* The angle reaches 3π, so its sine is off by float32's 1e-6 there. *)
  let close = float_rel ~rel:1e-5 ~abs:1e-5 in
  cover "a torque beyond ±2" (Float.abs torque > 2.);
  cover "the speed clipped" m.speed_clipped;
  cover "an angle beyond ±π" (Float.abs th > Float.pi);
  equal (pair close close) m.next (item state.angle, item state.speed);
  equal (observation close) ([| 3 |], m.seen) (observed o);
  equal close m.reward (item reward);
  equal bool false (item terminated)

let resets_pendulum () =
  let s, o = resets Pendulum.env in
  spans ~name:"angle" ~low:(r32 (-.Float.pi)) ~high:(r32 Float.pi)
    ~reach:(0.2 *. Float.pi) s.angle;
  spans ~name:"speed" ~low:(-1.) ~high:1. ~reach:0.2 s.speed;
  let lanes =
    Array.map2
      (fun th dth -> [| cos th; sin th; dth |])
      (Nx.to_array s.angle) (Nx.to_array s.speed)
  in
  equal
    (observation (float_rel ~rel:1e-6 ~abs:1e-7))
    ([| 256; 3 |], Array.concat (Array.to_list lanes))
    (observed o)

let pendulum =
  group "Pendulum"
    [
      prop ~count:300 "steps as Gymnasium's Pendulum-v1, and never terminates"
        pendulum_case steps_as_pendulum;
      test "resets its angle within [-π, π) and its speed within [-1, 1)"
        resets_pendulum;
    ]

(* every environment *)

let refuses name ~msg f =
  raises_match ~msg (Exn.invalid_arg ~sub:("Fehu_envs." ^ name)) f

let refuses_actions name (env : _ Fehu.Env.t) s actions =
  List.iter
    (fun a ->
      refuses name ~msg:(Printf.sprintf "action %d" a) (fun () ->
          env.step key s (i64 a)))
    actions

let pendulum_refusals () =
  equal float_exact 2. Pendulum.max_torque;
  let s = { Pendulum.angle = f32 0.; speed = f32 0. } in
  List.iter
    (fun (msg, a) ->
      refuses "Pendulum" ~msg (fun () -> Pendulum.env.step key s a))
    [
      ("shape []", Nx.scalar Nx.float32 0.);
      ("shape [2]", Nx.zeros Nx.float32 [| 2 |]);
      ("shape [1; 1]", Nx.zeros Nx.float32 [| 1; 1 |]);
      ("NaN", Nx.create Nx.float32 [| 1 |] [| Float.nan |]);
      ("+∞", Nx.create Nx.float32 [| 1 |] [| Float.infinity |]);
      ("-∞", Nx.create Nx.float32 [| 1 |] [| Float.neg_infinity |]);
    ]

let action_domains =
  [
    ( "Cart_pole",
      fun () ->
        equal int 2 Cart_pole.actions;
        refuses_actions "Cart_pole" Cart_pole.env
          { Cart_pole.x = f32 0.; dx = f32 0.; th = f32 0.; dth = f32 0. }
          [ -1; 2 ] );
    ( "Mountain_car",
      fun () ->
        equal int 3 Mountain_car.actions;
        refuses_actions "Mountain_car" Mountain_car.env
          { Mountain_car.position = f32 (-0.5); velocity = f32 0. }
          [ -1; 3 ] );
    ( "Grid_world",
      fun () ->
        equal (triple int int int) (5, 25, 4)
          (Grid_world.size, Grid_world.cells, Grid_world.actions);
        refuses_actions "Grid_world" Grid_world.env (i64 0) [ -1; 4 ] );
    ( "Random_walk",
      fun () ->
        equal int 2 Random_walk.actions;
        refuses_actions "Random_walk" Random_walk.env (f32 0.) [ -1; 2 ] );
    ("Pendulum", pendulum_refusals);
  ]

(* A state of distinct values 1, 2, …, and its arrays at their fields' names,
   in declaration order. *)
let scalar x = Witness.v Nx.float32 [||] [| x |]

let state_walks =
  [
    ( "Cart_pole",
      fun () ->
        let state =
          { Cart_pole.x = f32 1.; dx = f32 2.; th = f32 3.; dth = f32 4. }
        in
        ( [
            ("x", scalar 1.);
            ("dx", scalar 2.);
            ("th", scalar 3.);
            ("dth", scalar 4.);
          ],
          Witness.flatten (Nx.Ptree.v Cart_pole.walk_state) state ) );
    ( "Mountain_car",
      fun () ->
        ( [ ("position", scalar 1.); ("velocity", scalar 2.) ],
          Witness.flatten (Nx.Ptree.v Mountain_car.walk_state)
            { Mountain_car.position = f32 1.; velocity = f32 2. } ) );
    ( "Pendulum",
      fun () ->
        ( [ ("angle", scalar 1.); ("speed", scalar 2.) ],
          Witness.flatten (Nx.Ptree.v Pendulum.walk_state)
            { Pendulum.angle = f32 1.; speed = f32 2. } ) );
  ]

(* 4 lanes, limit 20, 64 steps from key 7, compiled and eagerly: the lanes
   after them and their rows. The jit is made once, with the table. *)
let as_eager env policy =
  let compiled = Rollout.compiled env policy ~steps:64 in
  fun () ->
    let start () = Rollout.start ~limit:20 env ~lanes:4 (Nx.Rng.key 7) in
    equal
      (pair
         (Witness.tree (Fehu.Lane.ptree env))
         (Witness.tree (Rollout.transitions env)))
      (Rollout.rows env policy ~steps:64 (start ()))
      (compiled (start ()))

let compiled_rollouts =
  [
    ("Cart_pole", as_eager Cart_pole.env (Rollout.discrete Cart_pole.actions));
    ( "Mountain_car",
      as_eager Mountain_car.env (Rollout.discrete Mountain_car.actions) );
    ( "Grid_world",
      as_eager Grid_world.env (Rollout.discrete Grid_world.actions) );
    ( "Random_walk",
      as_eager Random_walk.env (Rollout.discrete Random_walk.actions) );
    ("Pendulum", as_eager Pendulum.env (Rollout.torque ~low:(-3.) ~high:3.));
  ]

let every_environment =
  let run_row (_, f) = f () in
  group "every environment"
    [
      cases ~id:fst
        "exports its action domain and its step refuses actions outside it"
        action_domains run_row;
      cases ~id:fst "walks its state in field order" state_walks (fun (_, f) ->
          let expected, actual = f () in
          equal Witness.arrays expected actual);
      cases ~id:fst "compiled, its lanes step as they do eagerly"
        compiled_rollouts run_row;
    ]

let () =
  exit
    (run "Fehu_envs"
       [
         cart_pole;
         mountain_car;
         grid_world;
         random_walk;
         pendulum;
         every_environment;
       ])
