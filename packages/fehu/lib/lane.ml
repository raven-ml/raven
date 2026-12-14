(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A lane is the environment's state and observation, the episode's
   bookkeeping, and the limit, which the walk reports as an integer. *)
type ('s, 'o, 'd) t = {
  state : 's;
  observation : 'o;
  episode : 'd Episode.t;
  limit : int option;
}

let walk ws wo c t =
  let open Nx.Ptree.Walk in
  let state = field c "state" ws t.state in
  let observation = field c "observation" wo t.observation in
  let episode = field c "episode" Episode.walk t.episode in
  let limit = field c "limit" (option int) t.limit in
  { state; observation; episode; limit }

let ptree (env : _ Env.t) =
  Nx.Ptree.v (fun c t -> walk env.walk_state env.walk_observation c t)
let observation t = t.observation
let state t = t.state
let policy_key t = Episode.policy_key t.episode

let check_limit fn = function
  | Some n when n < 1 -> invalid_arg (Printf.sprintf "%s: limit %d < 1" fn n)
  | _ -> ()

let start ?limit (env : _ Env.t) key =
  check_limit "Fehu.Lane.start" limit;
  let episode = Episode.start key in
  let ~state, ~observation =
    Nx.Rng.refusing "Fehu.Lane.start" (fun () ->
        env.reset (Episode.reset_key episode))
  in
  { state; observation; episode; limit }

let dims x =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int (Nx.shape x))) ^ "]"

(* The restarted and continued state and observation, selected part by part
   where [last] holds. A reset and a step that differ in visits, dtype or
   shape break [Env.t]'s rule; the error names the first such path. The
   skeletons are compared only once [Nx.Ptree.map2] has refused. *)
let select (env : _ Env.t) last ~restarted ~continued =
  let fn = "Fehu.Lane.step" in
  let parts =
    Nx.Ptree.v (fun c (s, o) ->
        let open Nx.Ptree.Walk in
        let s = field c "state" env.walk_state s in
        let o = field c "observation" env.walk_observation o in
        (s, o))
  in
  let pick p r c =
    if Nx.shape r <> Nx.shape c then
      invalid_arg
        (Format.asprintf "%s: %a: %s after a reset, %s after a step" fn
           Nx.Ptree.Path.pp p (dims r) (dims c));
    Nx.where last r c
  in
  match Nx.Ptree.map2 parts pick restarted continued with
  | parts' -> parts'
  | exception Invalid_argument m
    when String.starts_with ~prefix:"Nx.Ptree.map2" m -> (
      let _, k = Nx.Ptree.flatten parts restarted in
      let _, k' = Nx.Ptree.flatten parts continued in
      match
        Nx.Ptree.Skeleton.diff ~this:"after a reset" k ~that:"after a step" k'
      with
      | Some d -> invalid_arg (fn ^ ": " ^ d)
      | None -> invalid_arg (fn ^ ": after a reset and after a step, " ^ m))

(* The next episode's reset runs at every step, whether or not the episode
   ends, so that one program serves the lanes that end and those that go on;
   compiled, the reset fuses into the step's kernels. *)
let step (env : _ Env.t) t a =
  let ep = t.episode in
  let ~state, ~observation:next_observation, ~reward, ~terminated =
    Nx.Rng.refusing "Fehu.Lane.step" (fun () ->
        env.step (Episode.env_key ep) t.state a)
  in
  if Nx.ndim reward <> 0 || Nx.ndim terminated <> 0 then
    invalid_arg
      (Printf.sprintf
         "Fehu.Lane.step: the environment's reward is %s and its termination \
          %s, not rank 0"
         (dims reward) (dims terminated));
  let adv =
    Episode.advance ~limit:t.limit ep ~reward ~terminated
      ~truncated:(Nx.zeros_like terminated)
  in
  let row =
    Transition.v ~observation:t.observation ~action:a ~reward ~terminated
      ~truncated:adv.cut ~next_observation ~score:adv.continued.score
      ~length:adv.continued.length
  in
  let ~state:s0, ~observation:o0 =
    Nx.Rng.refusing "Fehu.Lane.step" (fun () ->
        env.reset (Episode.next_reset_key ep))
  in
  let state, observation =
    select env adv.last ~restarted:(s0, o0)
      ~continued:(state, next_observation)
  in
  let episode = Episode.restart adv.last adv.continued in
  ({ state; observation; episode; limit = t.limit }, row)

let first_episodes ~limit ~last ~score ~length =
  let by = "Fehu.Lane.first_episodes" in
  if Nx.ndim last = 0 then invalid_arg (by ^ ": last has no time axis");
  let steps = Nx.dim 0 last in
  if steps < limit then
    invalid_arg (Printf.sprintf "%s: %d rows < limit %d" by steps limit);
  let first_length = Nx.get [ 0 ] length in
  Nx.check Nx.Ptree.tensor (Nx.equal_s first_length 1L) first_length
    (fun i l ->
      Invalid_argument
        (Printf.sprintf
           "%s: lane %s: row 0 has length %Ld, not 1, as for a lane stepped \
            before the rollout"
           by
           (String.concat "," (Array.to_list (Array.map string_of_int i)))
           (Nx.item [] l)));
  let ended = Nx.any ~axes:[ 0 ] last in
  Nx.check Nx.Ptree.unit ended () (fun i () ->
      Invalid_argument
        (Printf.sprintf "%s: lane %s: no last row" by
           (String.concat "," (Array.to_list (Array.map string_of_int i)))));
  let at = Nx.argmax ~axis:0 ~keepdims:true last in
  let first x = Nx.squeeze ~axes:[ 0 ] (Nx.take_along_axis ~axis:0 at x) in
  (first score, first length)
