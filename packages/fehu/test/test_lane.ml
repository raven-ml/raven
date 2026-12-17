(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Lane = Fehu.Lane
module Cart_pole = Fehu_envs.Cart_pole

(* The model is a lane of [keyed] in OCaml numbers, over Keys and
   Bookkeeping. [keyed] shows every key a lane derives: its observation is
   the words of the key it drew from, its state and reward a uniform draw u
   from that key, and it terminates where u < 1/4, or where the action is 1
   and u < 1/2, so the policy decides when episodes end. [still] never
   terminates; its variants break the environment's contract one way
   each. *)

type 'd drawn = { u : 'd Nx.float32_t }

let walk_drawn c s = { u = Nx.Ptree.Walk.(field c "u" tensor s.u) }
let draw k = Nx.Rng.uniform_at (Nx.Rng.placement k) ~key:k Nx.float32 [||]

let keyed =
  {
    Fehu.Env.reset =
      (fun k -> (~state:{ u = draw k }, ~observation:(Nx.Rng.to_tensor k)));
    step =
      (fun k _ a ->
        let u = draw k in
        ( ~state:{ u },
          ~observation:(Nx.Rng.to_tensor k),
          ~reward:u,
          ~terminated:
            (Nx.logical_or (Nx.less_s u 0.25)
               (Nx.logical_and (Nx.equal_s a 1L) (Nx.less_s u 0.5))) ));
    walk_state = walk_drawn;
    walk_observation = Nx.Ptree.Walk.tensor;
  }

let rows = Rollout.transitions keyed

(* A state of two rank-0 float32 parts, [a] then [b]. *)
type 'd parts = { a : 'd Nx.float32_t; b : 'd Nx.float32_t }

let walk_parts c p =
  let open Nx.Ptree.Walk in
  let a = field c "a" tensor p.a in
  let b = field c "b" tensor p.b in
  { a; b }

let zero k = Nx.scalar_at (Nx.Rng.placement k) Nx.float32 0.

let still =
  {
    Fehu.Env.reset =
      (fun k -> (~state:{ a = zero k; b = zero k }, ~observation:(zero k)));
    step =
      (fun _ s (_ : _ Nx.int64_t) ->
        ( ~state:s,
          ~observation:s.a,
          ~reward:s.a,
          ~terminated:(Nx.less_s s.a 0.) ));
    walk_state = walk_parts;
    walk_observation = (fun c o -> Nx.Ptree.Walk.(field c "s" tensor o));
  }

let action a = Nx.scalar Nx.int64 (Int64.of_int a)
let key = Nx.Rng.key 0

(* An Invalid_argument naming [fn], and [path] where given. *)
let refusal ?path fn e =
  Exn.invalid_arg ~sub:fn e
  && match path with None -> true | Some p -> Exn.invalid_arg ~sub:p e

(* A lane of [keyed]: its key ℓ, limit and bookkeeping, and what it shows,
   from the key the environment last drew from. *)
module Model = struct
  type t = {
    root : Nx.host Nx.Rng.key;
    limit : int option;
    book : Bookkeeping.t;
    observation : int32 array;
    u : float;
    policy : int32 array;
    mutable stepped : bool;
  }

  let at root limit (book : Bookkeeping.t) key =
    let n = book.length + 1 in
    {
      root;
      limit;
      book;
      observation = Keys.words key;
      u = Nx.item [] (draw key);
      policy = Keys.words (Keys.policy root ~episode:book.episode ~n);
      stepped = false;
    }

  let start seed limit =
    let refused = match limit with Some l -> l < 1 | None -> false in
    cover "start refused a limit below 1" refused;
    if refused then invalid_arg "Fehu.Lane.start";
    let root = Nx.Rng.key seed in
    at root limit Bookkeeping.start (Keys.reset root ~episode:0)

  (* The row of a step with action [a], and the lane after it. *)
  let advance m a =
    cover "a lane stepped again" m.stepped;
    m.stepped <- true;
    let episode = m.book.episode and n = m.book.length + 1 in
    let k = Keys.env m.root ~episode ~n in
    let u = Nx.item [] (draw k) in
    let terminated = u < 0.25 || (a = 1 && u < 0.5) in
    let r, book =
      Bookkeeping.step ~limit:m.limit m.book ~reward:u ~terminated
        ~truncated:false
    in
    cover "a lane without a limit" (m.limit = None);
    cover "an episode the action ended" (a = 1 && 0.25 <= u && u < 0.5);
    cover "an episode the limit cut" r.cut;
    cover "a terminal row at the limit" (terminated && m.limit = Some r.length);
    cover "a row of a later episode" (episode >= 1 && r.length >= 2);
    cover "Kahan's compensation changed the score" (r.score <> r.naive);
    let f32 x = Witness.v Nx.float32 [||] [| x |] in
    let row =
      [
        ("observation", Witness.v Nx.int32 [| 2 |] m.observation);
        ("action", Witness.v Nx.int64 [||] [| Int64.of_int a |]);
        ("reward", f32 u);
        ("discount", f32 r.discount);
        ("last", Witness.v Nx.bool [||] [| r.last |]);
        ("next_observation", Witness.v Nx.int32 [| 2 |] (Keys.words k));
        ("score", f32 r.score);
        ("length", Witness.v Nx.int64 [||] [| Int64.of_int r.length |]);
      ]
    in
    let key = if r.last then Keys.reset m.root ~episode:(episode + 1) else k in
    (row, at m.root m.limit book key)

  let step m a = snd (advance m a)
  let row m a = fst (advance m a)

  let pp ppf m =
    Format.fprintf ppf "episode %d, length %d, score %a, limit %s"
      m.book.episode m.book.length (Testable.pp float_exact) m.book.score
      (match m.limit with Some l -> string_of_int l | None -> "none")
end

let model =
  let lane =
    abstract "l" ~pp:Model.pp ~invariant:(fun (m : Model.t) l ->
        equal ~msg:"observation" (array int32) m.observation
          (Nx.to_array (Lane.observation l));
        equal ~msg:"state.u" float_exact m.u (Nx.item [] (Lane.state l).u);
        equal ~msg:"policy_key" (array int32) m.policy
          (Keys.words (Lane.policy_key l)))
  in
  let actions = Gen.int_range 0 1 in
  stateful
    "steps through its episodes by its key schedule and limit, and a step \
     leaves it unchanged"
    ~count:100 ~steps:30
    [
      command "start"
        (Gen.int_range 0 1000
        @-> Gen.option (Gen.int_range (-1) 4)
        @-> makes lane)
        Model.start
        (fun seed limit -> Lane.start ?limit keyed (Nx.Rng.key seed));
      command "step"
        (lane ^-> actions @-> makes lane)
        Model.step
        (fun l a -> fst (Lane.step keyed l (action a)));
      command "row"
        (lane ^-> actions @-> returns Witness.arrays)
        Model.row
        (fun l a ->
          Witness.flatten rows (snd (Lane.step keyed l (action a))));
    ]

(* The first row's [last], compiled once: one program per limit. *)
let first_last =
  Rune.jit
    Nx.Ptree.(Lane.ptree still @-> returns tensor)
    (fun l -> (snd (Lane.step still l (action 0))).last)

let a_lane =
  group "a lane"
    [
      model;
      test "carries its limit into a jit key" (fun () ->
          Compiled.here ();
          let last limit = first_last (Lane.start ?limit still key) in
          equal (list bool) [ true; false; false; true ]
            (List.map
               (fun limit -> Nx.item [] (last limit))
               [ Some 1; Some 2; None; Some 1 ]));
    ]

let keyed_40 = Rollout.compiled keyed (Rollout.discrete 2) ~steps:40
let keyed_64 = Rollout.compiled keyed (Rollout.discrete 2) ~steps:64
let keyed_128 = Rollout.compiled keyed (Rollout.discrete 2) ~steps:128
let cart_pole = Cart_pole.env
let pushes = Rollout.discrete Cart_pole.actions
let cart_pole_64 = Rollout.compiled cart_pole pushes ~steps:64
let cart_pole_128 = Rollout.compiled cart_pole pushes ~steps:128
let any x = Array.exists Fun.id (Nx.to_array x)

let alone_and_among =
  prop "a lane among many steps as the lane alone from its key" ~count:20
    Gen.(pair (int_range 0 1000) (int_range 0 15))
    (fun (seed, i) ->
      let root = Nx.Rng.key seed in
      let _, many = keyed_64 (Rollout.start ~limit:8 keyed ~lanes:16 root) in
      let ell = Nx.Rng.reshape [| 1 |] (Keys.lane root ~lanes:16 i) in
      let _, alone = keyed_64 (Rollout.start_keys ~limit:8 keyed ell) in
      let lane_i = Rollout.lane rows i many in
      cover "lane i is not lane 0" (i <> 0);
      cover "lane i ended an episode" (any lane_i.last);
      cover "the limit cut an episode of lane i"
        (any (Nx.logical_and lane_i.last (Nx.equal_s lane_i.discount 1.)));
      equal (Witness.tree rows) (Rollout.lane rows 0 alone) lane_i)

(* 64 then 64 compiled steps of 16 lanes against 128. *)
let split_whole env c64 c128 () =
  let rows = Rollout.transitions env in
  let lanes = Rollout.start ~limit:20 env ~lanes:16 (Nx.Rng.key 11) in
  let lanes', first = c64 lanes in
  let _, second = c64 lanes' in
  let _, whole = c128 lanes in
  satisfies ~claim:"an episode runs across the split" (array bool)
    (Array.exists not)
    (Nx.to_array (Nx.get [ 63 ] whole.Fehu.Transition.last));
  equal (Witness.tree rows) whole
    (Nx.Ptree.map2 rows (fun _ a b -> Nx.concatenate ~axis:0 [ a; b ]) first
       second)

(* Whether Kahan's compensation changed a score of [rows], [[T; N]] rows of
   lanes started with [limit], fed through Bookkeeping lane by lane. *)
let compensated ~limit (rows : (_, _, _) Fehu.Transition.t) =
  let reward = Nx.to_array rows.reward in
  let discount = Nx.to_array rows.discount in
  let t = Nx.dim 0 rows.reward and n = Nx.dim 1 rows.reward in
  let lane i =
    let rec go book r =
      r < t
      &&
      let j = (r * n) + i in
      let row, book =
        Bookkeeping.step ~limit book ~reward:reward.(j)
          ~terminated:(discount.(j) = 0.) ~truncated:false
      in
      row.score <> row.naive || go book (r + 1)
    in
    go Bookkeeping.start 0
  in
  List.exists lane (List.init n Fun.id)

let lanes_together =
  group "lanes together"
    [
      alone_and_among;
      cases "a rollout split in two is the rollout whole" ~id:fst
        [
          ( "keyed, whose rows show its keys",
            split_whole keyed keyed_64 keyed_128 );
          ( "Cart_pole, whose rows show its state",
            split_whole cart_pole cart_pole_64 cart_pole_128 );
        ]
        (fun (_, check) -> check ());
      prop "compiled, lanes step as they do eagerly" ~count:20
        (Gen.int_range 0 1000) (fun seed ->
          let lanes = Rollout.start ~limit:8 keyed ~lanes:4 (Nx.Rng.key seed) in
          let _, compiled = keyed_40 lanes in
          cover "Kahan's compensation changed a compiled score"
            (compensated ~limit:(Some 8) compiled);
          equal (Witness.tree rows)
            (snd (Rollout.rows keyed (Rollout.discrete 2) ~steps:40 lanes))
            compiled);
    ]

(* [still] whose step's outputs [f] rewrites. *)
let rewritten f =
  {
    still with
    Fehu.Env.step =
      (fun k s a ->
        let ~state, ~observation, ~reward, ~terminated = still.step k s a in
        f ~state ~observation ~reward ~terminated);
  }

(* A state part present after a reset and absent after a step. *)
let vanishing =
  {
    Fehu.Env.reset = (fun k -> (~state:(Some (zero k)), ~observation:(zero k)));
    step =
      (fun k _ (_ : _ Nx.int64_t) ->
        ( ~state:None,
          ~observation:(zero k),
          ~reward:(zero k),
          ~terminated:(Nx.less_s (zero k) 0.) ));
    walk_state = (fun c s -> Nx.Ptree.Walk.(field c "part" (option tensor) s));
    walk_observation = Nx.Ptree.Walk.tensor;
  }

(* A state part float32 after a reset and int64 after a step. *)
let retyped =
  {
    Fehu.Env.reset = (fun k -> (~state:(Nx.P (zero k)), ~observation:(zero k)));
    step =
      (fun k _ (_ : _ Nx.int64_t) ->
        ( ~state:(Nx.P (Nx.cast Nx.int64 (zero k))),
          ~observation:(zero k),
          ~reward:(zero k),
          ~terminated:(Nx.less_s (zero k) 0.) ));
    walk_state = (fun c s -> Packed.field "part" c s);
    walk_observation = Nx.Ptree.Walk.tensor;
  }

let step_refuses ?path env () =
  let l = Lane.start env key in
  raises_match (refusal ?path "Fehu.Lane.step") (fun () ->
      Lane.step env l (action 0))

(* Where an environment's fault happens: in the first reset, which [start]
   runs; in a step; or in the next episode's reset, which every step
   runs. *)
type place = First_reset | Step | Next_reset

(* [still], running [fault] at [place]. *)
let faulty place fault =
  let resets = ref 0 in
  {
    still with
    Fehu.Env.reset =
      (fun k ->
        incr resets;
        if place = First_reset || (place = Next_reset && !resets >= 2) then
          fault ();
        still.reset k);
    step =
      (fun k s a ->
        if place = Step then fault ();
        still.step k s a);
  }

(* Starts a lane of [env] and, unless the fault is in its first reset,
   steps it. *)
let meet place env () =
  let l = Lane.start env key in
  if place <> First_reset then ignore (Lane.step env l (action 0))

let keyless () = ignore (Nx.Rng.uniform Nx.float32 [||])
let name (n, _, _) = n

let faults =
  let broadcast x = Nx.broadcast_to [| 2 |] x in
  group "an environment's faults"
    [
      cases
        "step refuses a reward or termination not of rank 0, and a state or \
         observation unlike the reset's in visits, dtype or shape, naming \
         its first path"
        ~id:fst
        [
          ( "a reward of shape [1]",
            step_refuses
              (rewritten (fun ~state ~observation ~reward ~terminated ->
                   ( ~state,
                     ~observation,
                     ~reward:(Nx.reshape [| 1 |] reward),
                     ~terminated ))) );
          ( "a termination of shape [1; 1]",
            step_refuses
              (rewritten (fun ~state ~observation ~reward ~terminated ->
                   ( ~state,
                     ~observation,
                     ~reward,
                     ~terminated:(Nx.reshape [| 1; 1 |] terminated) ))) );
          ( "both state parts broadcast to [2], at state.a",
            step_refuses ~path:"state.a"
              (rewritten (fun ~state ~observation ~reward ~terminated ->
                   ( ~state:{ a = broadcast state.a; b = broadcast state.b },
                     ~observation,
                     ~reward,
                     ~terminated ))) );
          ( "an observation of shape [1], at observation.s",
            step_refuses ~path:"observation.s"
              (rewritten (fun ~state ~observation ~reward ~terminated ->
                   ( ~state,
                     ~observation:(Nx.reshape [| 1 |] observation),
                     ~reward,
                     ~terminated ))) );
          ( "a state part absent after a step, at state.part",
            step_refuses ~path:"state.part" vanishing );
          ( "a state part int64 after a step, at state.part",
            step_refuses ~path:"state.part" retyped );
        ]
        (fun (_, check) -> check ());
      cases "a draw without a key is refused, at start and at a step" ~id:name
        [
          ("in the first reset, by start", First_reset, "Fehu.Lane.start");
          ("in a step, by step", Step, "Fehu.Lane.step");
          ( "in the next episode's reset, by step",
            Next_reset,
            "Fehu.Lane.step" );
        ]
        (fun (_, place, fn) ->
          raises_match (refusal fn) (meet place (faulty place keyless)));
      cases "what the environment raises passes on" ~id:name
        [
          ("the first reset's, from start", First_reset, "reset");
          ("a step's, from step", Step, "step");
          ("the next episode's reset's, from step", Next_reset, "reset");
        ]
        (fun (_, place, what) ->
          let env = faulty place (fun () -> failwith what) in
          raises (Failure what) (meet place env));
    ]

(* Rows of lanes just started with [limit], [[t; lanes]] in C order: each
   lane's length rises from 1 and restarts after a last row, which comes
   where [ends] drew one or where the length reaches the limit. *)
type rollout = {
  lanes : int;
  limit : int;
  t : int;
  last : bool array;
  length : int64 array;
}

let rollout ~lanes ~limit ~t ends =
  let last = Array.make (t * lanes) false in
  let length = Array.make (t * lanes) 0L in
  for i = 0 to lanes - 1 do
    let n = ref 1 in
    for r = 0 to t - 1 do
      let j = (r * lanes) + i in
      length.(j) <- Int64.of_int !n;
      last.(j) <- ends.(j) || !n = limit;
      n := if last.(j) then 1 else !n + 1
    done
  done;
  { lanes; limit; t; last; length }

let pp_rollout ppf r =
  Format.fprintf ppf "@[<v>limit %d, %d lanes, lengths with * where last:"
    r.limit r.lanes;
  for row = 0 to r.t - 1 do
    Format.fprintf ppf "@,row %d:" row;
    for i = 0 to r.lanes - 1 do
      let j = (row * r.lanes) + i in
      Format.fprintf ppf " %Ld%s" r.length.(j) (if r.last.(j) then "*" else "")
    done
  done;
  Format.fprintf ppf "@]"

let rollouts =
  Gen.(
    with_pp pp_rollout
      (let* lanes = int_range 1 3 in
       let* limit = int_range 1 5 in
       let* t = int_range limit (limit + 3) in
       let size = int_range (t * lanes) (t * lanes) in
       let+ ends =
         array ~size (of_list ~pp:Format.pp_print_bool [ false; false; true ])
       in
       rollout ~lanes ~limit ~t ends))

(* The score of element [j] of rows of [lanes] lanes, row · 10 + lane:
   distinct in every row and lane. *)
let score ~lanes j = Float.of_int ((j / lanes * 10) + (j mod lanes))

let is_each_lanes_first_episode r =
  let first i =
    let rec go row =
      let j = (row * r.lanes) + i in
      if r.last.(j) then j else go (row + 1)
    in
    go 0
  in
  let firsts = Array.init r.lanes first in
  let ends_again j =
    let rec go j = j < r.t * r.lanes && (r.last.(j) || go (j + r.lanes)) in
    go (j + r.lanes)
  in
  cover "a first episode cut at the limit"
    (Array.exists (fun j -> r.length.(j) = Int64.of_int r.limit) firsts);
  cover "a first episode ending at row 0"
    (Array.exists (fun j -> j < r.lanes) firsts);
  cover "a lane with a later last row" (Array.exists ends_again firsts);
  cover "rows past the limit" (r.t > r.limit);
  let shape = [| r.t; r.lanes |] in
  let scores = Array.init (r.t * r.lanes) (score ~lanes:r.lanes) in
  let s, n =
    Lane.first_episodes ~limit:r.limit
      ~last:(Nx.create Nx.bool shape r.last)
      ~score:(Nx.create Nx.float32 shape scores)
      ~length:(Nx.create Nx.int64 shape r.length)
  in
  let lanewise dtype f = Witness.v dtype [| r.lanes |] (Array.map f firsts) in
  equal Witness.arrays
    [
      ("score", lanewise Nx.float32 (Array.get scores));
      ("length", lanewise Nx.int64 (Array.get r.length));
    ]
    [ ("score", Nx.P s); ("length", Nx.P n) ]

(* The check that [first_episodes] refuses these rows, with [message] in
   its error where given. *)
let refuses ?message ~limit ~last ~score ~length () () =
  raises_match (refusal ?path:message "Fehu.Lane.first_episodes") (fun () ->
      Lane.first_episodes ~limit ~last ~score ~length)

let first_episodes =
  let rows4 dtype l = Nx.create dtype [| 4; 2 |] l in
  (* Four rows of two lanes started with a limit of 4: lane 0 ends at rows 1
     and 3, lane 1 at the limit. *)
  let started = rows4 Nx.int64 [| 1L; 1L; 2L; 2L; 1L; 3L; 2L; 4L |] in
  let ends =
    rows4 Nx.bool [| false; false; true; false; false; false; true; true |]
  in
  let score = Nx.zeros Nx.float32 [| 4; 2 |] in
  group "first_episodes"
    [
      prop "is each lane's first episode's score and length" ~count:200
        rollouts is_each_lanes_first_episode;
      cases
        "refuses rows fewer than the limit or without a time axis, and fails \
         its check on a lane stepped before the rollout or never ending"
        ~id:fst
        [
          ( "4 rows for a limit of 5",
            refuses ~limit:5 ~last:ends ~score ~length:started () );
          ( "last of rank 0",
            refuses ~limit:1 ~last:(Nx.scalar Nx.bool true)
              ~score:(Nx.scalar Nx.float32 0.)
              ~length:(Nx.scalar Nx.int64 1L) () );
          ( "lane 1's row 0 of length 2",
            refuses
              ~message:
                "lane 1: row 0 has length 2, not 1, as for a lane stepped \
                 before the rollout"
              ~limit:4 ~last:ends ~score
              ~length:(rows4 Nx.int64 [| 1L; 2L; 2L; 3L; 1L; 4L; 2L; 5L |])
              () );
          ( "lane 1 without a last row",
            refuses ~limit:4
              ~last:
                (rows4 Nx.bool
                   [| false; false; true; false; false; false; true; false |])
              ~score ~length:started () );
        ]
        (fun (_, check) -> check ());
    ]

let () =
  exit (run "Fehu.Lane" [ a_lane; lanes_together; faults; first_episodes ])
