(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('o, 'a) binding = {
  lanes : int;
  walk_observation :
    'p 'q. ('p, 'q, Nx.host, Nx.host) Nx.Ptree.Walk.cursor -> 'o -> 'o;
  reset : Nx.host Nx.bool_t -> Nx.host Nx.int64_t -> 'o;
  step :
    'a ->
    observation:'o
    * reward:Nx.host Nx.float32_t
    * terminated:Nx.host Nx.bool_t
    * truncated:Nx.host Nx.bool_t;
  close : unit -> unit;
}

(* A pool whose step raised may have advanced its simulators and not its
   bookkeeping: it can only be closed. *)
type status = Open | Failed | Closed

(* A pool's observation and bookkeeping change at each step, with no lock:
   one domain uses a pool at a time. *)
type ('o, 'a) t = {
  binding : ('o, 'a) binding;
  limit : int option;
  mutable observation : 'o;
  mutable episode : Nx.host Episode.t;
  mutable status : status;
}

let dims x =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int (Nx.shape x))) ^ "]"

let observations (b : ('o, _) binding) : ('o, Nx.host) Nx.Ptree.t =
  Nx.Ptree.v (fun c o -> b.walk_observation c o)

(* Every observation array has [lanes] rows. *)
let check_rows fn b o =
  Nx.Ptree.fold (observations b)
    (fun p x () ->
      if Nx.ndim x = 0 || Nx.dim 0 x <> b.lanes then
        invalid_arg
          (Format.asprintf
             "%s: the binding returned observation %a of shape %s for %d lanes"
             fn Nx.Ptree.Path.pp p (dims x) b.lanes))
    o ()

(* [x] is [[lanes]]. *)
let check_lanewise fn b what x =
  if Nx.shape x <> [| b.lanes |] then
    invalid_arg
      (Printf.sprintf "%s: the binding returned %s of shape %s, not [%d]" fn
         what (dims x) b.lanes)

(* Observations [o], refused unless they have [like]'s visits, dtypes and
   shapes. *)
let shaped_like fn b what ~like o =
  let pick p x y =
    if Nx.shape x <> Nx.shape y then
      invalid_arg
        (Format.asprintf "%s: the binding returned %s %a of shape %s, not %s"
           fn what Nx.Ptree.Path.pp p (dims x) (dims y));
    x
  in
  match Nx.Ptree.map2 (observations b) pick o like with
  | o -> o
  | exception Invalid_argument m
    when String.starts_with ~prefix:"Nx.Ptree.map2" m ->
      invalid_arg
        (Printf.sprintf "%s: the binding returned %s unlike the last, %s" fn
           what m)

let usable fn t =
  match t.status with
  | Open -> ()
  | Failed -> invalid_arg (fn ^ ": the pool failed in an earlier step; close it")
  | Closed -> invalid_arg (fn ^ ": the pool is closed")

(* (w0 lsl 32) lor w1 of each lane's reset key, its words unsigned. *)
let seeds key =
  let w = Nx.cast Nx.int64 (Nx.Rng.to_tensor key) in
  let unsigned x = Nx.bitwise_and x (Nx.scalar Nx.int64 0xFFFF_FFFFL) in
  let w0 = unsigned (Nx.get [ 0 ] (Nx.moveaxis (-1) 0 w)) in
  let w1 = unsigned (Nx.get [ 1 ] (Nx.moveaxis (-1) 0 w)) in
  Nx.bitwise_or (Nx.lshift w0 32) w1

let start ?limit b key =
  let fn = "Fehu.Pool.start" in
  (match limit with
  | Some n when n < 1 -> invalid_arg (Printf.sprintf "%s: limit %d < 1" fn n)
  | _ -> ());
  if b.lanes < 1 then invalid_arg (Printf.sprintf "%s: %d lanes < 1" fn b.lanes);
  let words = Nx.Rng.to_tensor key in
  if Nx.ndim words <> 1 then
    invalid_arg
      (Printf.sprintf "%s: a batch of keys of shape %s; start from one key" fn
         (dims words));
  let episode = Episode.start (Nx.Rng.split_batch ~n:b.lanes key) in
  let mask = Nx.full Nx.bool [| b.lanes |] true in
  let observation =
    match
      let o = b.reset mask (seeds (Episode.reset_key episode)) in
      check_rows fn b o;
      o
    with
    | o -> o
    | exception e ->
        let bt = Printexc.get_raw_backtrace () in
        b.close ();
        Printexc.raise_with_backtrace e bt
  in
  { binding = b; limit; observation; episode; status = Open }

let observation t =
  usable "Fehu.Pool.observation" t;
  t.observation

let policy_keys t =
  usable "Fehu.Pool.policy_keys" t;
  Episode.policy_key t.episode

let advance fn t a =
  let b = t.binding in
  let ~observation:next_observation, ~reward, ~terminated, ~truncated =
    b.step a
  in
  let next_observation =
    shaped_like fn b "observation" ~like:t.observation next_observation
  in
  check_lanewise fn b "reward" reward;
  check_lanewise fn b "terminated" terminated;
  check_lanewise fn b "truncated" truncated;
  let adv =
    Episode.advance ~limit:t.limit t.episode ~reward ~terminated ~truncated
  in
  let row =
    Transition.v ~observation:t.observation ~action:a ~reward ~terminated
      ~truncated:adv.cut ~next_observation ~score:adv.continued.score
      ~length:adv.continued.length
  in
  let observation =
    if not (Nx.item [] (Nx.any adv.last)) then next_observation
    else
      let reset = b.reset adv.last (seeds (Episode.next_reset_key t.episode)) in
      let reset =
        shaped_like fn b "reset observation" ~like:next_observation reset
      in
      Nx.Ptree.map2 (observations b)
        (fun _ r o ->
          let shape =
            Array.init (Nx.ndim o) (fun i -> if i = 0 then b.lanes else 1)
          in
          Nx.where (Nx.reshape shape adv.last) r o)
        reset next_observation
  in
  t.observation <- observation;
  t.episode <- Episode.restart adv.last adv.continued;
  row

let step t a =
  let fn = "Fehu.Pool.step" in
  usable fn t;
  match advance fn t a with
  | row -> row
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      t.status <- Failed;
      Printexc.raise_with_backtrace e bt

let close t =
  match t.status with
  | Closed -> ()
  | Open | Failed ->
      t.status <- Closed;
      t.binding.close ()
