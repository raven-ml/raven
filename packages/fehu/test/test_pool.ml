(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Pool = Fehu.Pool

(* The model is a pool in OCaml numbers, over Keys and Bookkeeping, with the
   calls its binding must receive. The binding is [counters]: simulators
   that count their steps, log every call, take each step's outcomes from
   the test, and break one way each under a fault. Their reset fills the
   rows of the lanes it must leave with junk, which the pool must ignore. *)

(* The binding's calls. *)
type event =
  | Reset of (int * int64) list  (** The restarted lanes, with their seeds. *)
  | Step of int64 array  (** The actions. *)
  | Close

let pp_event ppf = function
  | Reset l ->
      let pp_lane ppf (i, s) = Format.fprintf ppf "(%d, %LdL)" i s in
      Format.fprintf ppf "Reset [%a]"
        (Format.pp_print_list ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
           pp_lane)
        l
  | Step a -> Format.fprintf ppf "Step %a" (Testable.pp (array int64)) a
  | Close -> Format.pp_print_string ppf "Close"

let event = Testable.make ~pp:pp_event ~equal:( = )

(* How a binding breaks, and its name in the report. *)
type fault =
  | Step_raises
  | Restart_raises
  | Restart_rows
  | Reward_shape
  | Terminated_shape
  | Truncated_shape
  | Observation_shape

let faults =
  [
    (Step_raises, "the binding's step raises");
    (Restart_raises, "the binding's restart raises");
    (Restart_rows, "a restart of lanes + 1 rows");
    (Reward_shape, "a reward of shape [lanes; 1]");
    (Terminated_shape, "a termination of shape [lanes + 1]");
    (Truncated_shape, "a truncation of shape [lanes + 1]");
    (Observation_shape, "a count of shape [lanes; 1]");
  ]

let pp_fault ppf f = Format.pp_print_string ppf (List.assoc f faults)
let restarts = function Restart_raises | Restart_rows -> true | _ -> false

(* One simulator's step: the action it is given and its outcome. Rewards
   are not dyadic, so Kahan's compensation is at work. *)
type outcome = {
  action : int;
  reward : float;
  terminated : bool;
  truncated : bool;
}

let pp_outcome ppf o =
  Format.fprintf ppf "{ action %d; reward %a%s%s }" o.action
    (Testable.pp float_exact) o.reward
    (if o.terminated then "; terminated" else "")
    (if o.truncated then "; truncated" else "")

(* Four outcomes, of which a pool of [lanes] takes the first [lanes]. The
   rewards are ones whose float32 sums round within three or four steps, so
   that Kahan's compensation shows in short episodes; ends are rare, so that
   episodes run that long. *)
let outcomes =
  let one_in k =
    Gen.of_list ~pp:Format.pp_print_bool
      (List.init (k - 1) (fun _ -> false) @ [ true ])
  in
  let outcome =
    Gen.(
      with_pp pp_outcome
        (let+ action = int_range 0 2
         and+ reward =
           of_list ~pp:(Testable.pp float_exact)
             (List.map Bookkeeping.f32 [ 0.3; 0.7; 0.9; -1.9 ])
         and+ terminated = one_in 10
         and+ truncated = one_in 12 in
         { action; reward; terminated; truncated }))
  in
  Gen.array ~size:(Gen.int_range 4 4) outcome

(* A simulator's observation: [count], its steps since its reset, float32
   [[lanes]]; and [tag], [[count; lane]] per lane, int64 [[lanes; 2]]. *)
type 'd observation = { count : 'd Nx.float32_t; tag : 'd Nx.int64_t }

let walk_observation c o =
  let open Nx.Ptree.Walk in
  let count = field c "count" tensor o.count in
  let tag = field c "tag" tensor o.tag in
  { count; tag }

let observations = Nx.Ptree.v walk_observation
let rows = Fehu.Transition.ptree observations Nx.Ptree.tensor

(* [rows] observations, [count i] in row [i], or junk, [-7] in every
   element, where it is [None]. *)
let observe rows count =
  let elt i j =
    match count i with None -> -7 | Some n -> if j = 0 then n else i
  in
  {
    count =
      Nx.create Nx.float32 [| rows |]
        (Array.init rows (fun i -> Float.of_int (elt i 0)));
    tag =
      Nx.create Nx.int64 [| rows; 2 |]
        (Array.init (2 * rows) (fun k -> Int64.of_int (elt (k / 2) (k mod 2))));
  }

type counters = {
  lanes : int;
  n : int array;
  mutable log : event list;  (** Newest first. *)
  mutable outcomes : outcome array;
  mutable fault : fault option;
  mutable close_raises : bool;
}

let counters lanes =
  {
    lanes;
    n = Array.make lanes 0;
    log = [];
    outcomes = [||];
    fault = None;
    close_raises = false;
  }

let binding sim =
  let lanes = sim.lanes and broken f = sim.fault = Some f in
  let flags f = Nx.create Nx.bool [| lanes |] (Array.map f sim.outcomes) in
  let one_more = Nx.zeros Nx.bool [| lanes + 1 |] in
  {
    Pool.lanes;
    walk_observation;
    reset =
      (fun mask seeds ->
        let mask = Nx.to_array mask and seeds = Nx.to_array seeds in
        let masked = List.filter (Array.get mask) (List.init lanes Fun.id) in
        sim.log <- Reset (List.map (fun i -> (i, seeds.(i))) masked) :: sim.log;
        if broken Restart_raises then failwith "reset";
        List.iter (fun i -> sim.n.(i) <- 0) masked;
        let rows = if broken Restart_rows then lanes + 1 else lanes in
        observe rows (fun i -> if i < lanes && mask.(i) then Some 0 else None));
    step =
      (fun a ->
        sim.log <- Step (Nx.to_array a) :: sim.log;
        if broken Step_raises then failwith "step";
        Array.iteri (fun i k -> sim.n.(i) <- k + 1) sim.n;
        let o = observe lanes (fun i -> Some sim.n.(i)) in
        let reward =
          Nx.create Nx.float32 [| lanes |]
            (Array.map (fun o -> o.reward) sim.outcomes)
        in
        ( ~observation:
            (if broken Observation_shape then
               { o with count = Nx.reshape [| lanes; 1 |] o.count }
             else o),
          ~reward:
            (if broken Reward_shape then Nx.reshape [| lanes; 1 |] reward
             else reward),
          ~terminated:
            (if broken Terminated_shape then one_more
             else flags (fun o -> o.terminated)),
          ~truncated:
            (if broken Truncated_shape then one_more
             else flags (fun o -> o.truncated)) ));
    close =
      (fun () ->
        sim.log <- Close :: sim.log;
        if sim.close_raises then failwith "close");
  }

(* What a call of [fn] gave, as the model states it: its result, a refusal
   naming [fn], or what the binding raised. *)
let outcome fn f =
  match f () with
  | v -> Ok v
  | exception (Invalid_argument _ as e) when Exn.invalid_arg ~sub:fn e ->
      Error (Invalid_argument fn)
  | exception (Failure _ as e) -> Error e

let raised =
  Testable.make
    ~pp:(fun ppf e -> Format.pp_print_string ppf (Printexc.to_string e))
    ~equal:( = )

module Model = struct
  type status = Open | Failed | Closed

  type t = {
    lanes : int;
    limit : int option;
    ells : Nx.host Nx.Rng.key array;
    books : Bookkeeping.t array;
    n : int array;
    mutable status : status;
    mutable log : event list;  (** Newest first. *)
  }

  let reset m lanes =
    let seed i = Keys.seed m.ells.(i) ~episode:m.books.(i).episode in
    Reset (List.map (fun i -> (i, seed i)) lanes)

  let start lanes limit seed =
    cover "a pool of one lane" (lanes = 1);
    let root = Nx.Rng.key seed in
    let m =
      {
        lanes;
        limit;
        ells = Array.init lanes (Keys.lane root ~lanes);
        books = Array.make lanes Bookkeeping.start;
        n = Array.make lanes 0;
        status = Open;
        log = [];
      }
    in
    m.log <- [ reset m (List.init lanes Fun.id) ];
    m

  let usable fn m =
    cover "a failed pool refused a call" (m.status = Failed);
    cover "a closed pool refused a call" (m.status = Closed);
    if m.status = Open then Ok () else Error (Invalid_argument fn)

  let observation_arrays ?(at = "") m =
    let tag i k = [| Int64.of_int k; Int64.of_int i |] in
    [
      ( at ^ "count",
        Witness.v Nx.float32 [| m.lanes |] (Array.map Float.of_int m.n) );
      ( at ^ "tag",
        Witness.v Nx.int64 [| m.lanes; 2 |]
          (Array.concat (Array.to_list (Array.mapi tag m.n))) );
    ]

  let policy_words m =
    let policy i (b : Bookkeeping.t) =
      Keys.words (Keys.policy m.ells.(i) ~episode:b.episode ~n:(b.length + 1))
    in
    Array.concat (Array.to_list (Array.mapi policy m.books))

  let observation m =
    Result.map
      (fun () -> observation_arrays m)
      (usable "Fehu.Pool.observation" m)

  let policy_keys m =
    Result.map (fun () -> policy_words m) (usable "Fehu.Pool.policy_keys" m)

  let fail m e =
    m.status <- Failed;
    Error e

  (* The labels of a step that made [rows], counted where it [passes]. *)
  let label m ~passes (outcomes : outcome array) (rows : Bookkeeping.row array)
      =
    let some p = passes && Array.exists Fun.id (Array.mapi p rows) in
    cover "a simulator terminated"
      (some (fun i _ -> outcomes.(i).terminated));
    cover "a simulator truncated without terminating, with discount 1"
      (some (fun i _ -> outcomes.(i).truncated && not outcomes.(i).terminated));
    cover "the limit cut an episode"
      (some (fun i r -> r.cut && not outcomes.(i).truncated));
    cover "some lanes ended while others continued"
      (some (fun _ r -> r.last) && some (fun _ r -> not r.last));
    cover "a row of a restarted lane's later episode"
      (some (fun i r -> m.books.(i).episode >= 1 && r.length >= 2));
    cover "Kahan's compensation changed a score"
      (some (fun _ r -> r.score <> r.naive))

  let step m fault (outcomes : outcome array) =
    match usable "Fehu.Pool.step" m with
    | Error e -> Error e
    | Ok () -> (
        let outcomes = Array.sub outcomes 0 m.lanes in
        let actions = Array.map (fun o -> Int64.of_int o.action) outcomes in
        m.log <- Step actions :: m.log;
        let advanced =
          Array.mapi
            (fun i o ->
              Bookkeeping.step ~limit:m.limit m.books.(i) ~reward:o.reward
                ~terminated:o.terminated ~truncated:o.truncated)
            outcomes
        in
        let rows = Array.map fst advanced in
        let ended =
          List.filter (fun i -> rows.(i).last) (List.init m.lanes Fun.id)
        in
        let fires f = fault = Some f && ((not (restarts f)) || ended <> []) in
        let passes = not (List.exists (fun (f, _) -> fires f) faults) in
        List.iter (fun (f, name) -> cover ("fired: " ^ name) (fires f)) faults;
        cover "a restart fault with no lane ending, and the step passed"
          (fault <> None && passes);
        label m ~passes outcomes rows;
        match fault with
        | Some f when fires f && not (restarts f) ->
            fail m
              (if f = Step_raises then Failure "step"
               else Invalid_argument "Fehu.Pool.step")
        | _ -> (
            let lanewise dtype f =
              Witness.v dtype [| m.lanes |] (Array.map f rows)
            in
            let observation = observation_arrays ~at:"observation." m in
            Array.iteri (fun i k -> m.n.(i) <- k + 1) m.n;
            let row =
              observation
              @ [
                  ("action", Witness.v Nx.int64 [| m.lanes |] actions);
                  ( "reward",
                    Witness.v Nx.float32 [| m.lanes |]
                      (Array.map (fun o -> o.reward) outcomes) );
                  ("discount", lanewise Nx.float32 (fun r -> r.discount));
                  ("last", lanewise Nx.bool (fun r -> r.last));
                ]
              @ observation_arrays ~at:"next_observation." m
              @ [
                  ("score", lanewise Nx.float32 (fun r -> r.score));
                  ( "length",
                    lanewise Nx.int64 (fun r -> Int64.of_int r.length) );
                ]
            in
            Array.iteri (fun i (_, b) -> m.books.(i) <- b) advanced;
            List.iter (fun i -> m.n.(i) <- 0) ended;
            if ended <> [] then m.log <- reset m ended :: m.log;
            match fault with
            | Some Restart_raises when ended <> [] -> fail m (Failure "reset")
            | Some Restart_rows when ended <> [] ->
                fail m (Invalid_argument "Fehu.Pool.step")
            | _ -> Ok row))

  let close m raises =
    cover "a closed pool closed again" (m.status = Closed);
    cover "the binding's close raised" (m.status <> Closed && raises);
    if m.status = Closed then Ok ()
    else begin
      m.status <- Closed;
      m.log <- Close :: m.log;
      if raises then Error (Failure "close") else Ok ()
    end

  let pp ppf m =
    let pp_book ppf (b : Bookkeeping.t) =
      Format.fprintf ppf "%d:%d" b.episode b.length
    in
    Format.fprintf ppf "%s, limit %s, episode:length %a"
      (match m.status with
      | Open -> "open"
      | Failed -> "failed"
      | Closed -> "closed")
      (match m.limit with Some l -> string_of_int l | None -> "none")
      (Format.pp_print_list ~pp_sep:Format.pp_print_space pp_book)
      (Array.to_list m.books)
end

let model =
  let pool =
    abstract "p" ~pp:Model.pp
      ~invariant:(fun (m : Model.t) (p, sim) ->
        equal ~msg:"the binding's calls" (list event) (List.rev m.log)
          (List.rev sim.log);
        if m.status = Open then begin
          equal ~msg:"observation" Witness.arrays (Model.observation_arrays m)
            (Witness.flatten observations (Pool.observation p));
          equal ~msg:"policy_keys" (array int32) (Model.policy_words m)
            (Keys.words (Pool.policy_keys p))
        end)
      ~release:(fun (p, _) -> Pool.close p)
  in
  let returns_or_raises w = returns (result w raised) in
  let step (p, sim) outcomes =
    sim.outcomes <- Array.sub outcomes 0 sim.lanes;
    let a = Array.map (fun o -> Int64.of_int o.action) sim.outcomes in
    let a = Nx.create Nx.int64 [| sim.lanes |] a in
    outcome "Fehu.Pool.step" (fun () -> Witness.flatten rows (Pool.step p a))
  in
  let step_command =
    command "step"
      (pool ^-> outcomes @-> returns_or_raises Witness.arrays)
      (fun m -> Model.step m None)
      step
  in
  stateful
    "restarts only the lanes that ended, keeps a lane's bookkeeping and keys, \
     and once failed or closed refuses all but close"
    ~count:200 ~steps:30
    [
      command "start"
        (Gen.int_range 1 4
        @-> Gen.option (Gen.int_range 1 8)
        @-> Gen.int_range 0 1000
        @-> makes pool)
        Model.start
        (fun lanes limit seed ->
          let sim = counters lanes in
          (Pool.start ?limit (binding sim) (Nx.Rng.key seed), sim));
      (* Twice, so that a pool steps often enough between faults and closes
         for its episodes to run long and its lanes to restart. *)
      step_command;
      step_command;
      command "faulty_step"
        (pool
        ^-> Gen.of_list ~pp:pp_fault (List.map fst faults)
        @-> outcomes
        @-> returns_or_raises Witness.arrays)
        (fun m f -> Model.step m (Some f))
        (fun (p, sim) f o ->
          sim.fault <- Some f;
          Fun.protect
            ~finally:(fun () -> sim.fault <- None)
            (fun () -> step (p, sim) o));
      command "observation"
        (pool ^-> returns_or_raises Witness.arrays)
        Model.observation
        (fun (p, _) ->
          outcome "Fehu.Pool.observation" (fun () ->
              Witness.flatten observations (Pool.observation p)));
      command "policy_keys"
        (pool ^-> returns_or_raises (array int32))
        Model.policy_keys
        (fun (p, _) ->
          outcome "Fehu.Pool.policy_keys" (fun () ->
              Keys.words (Pool.policy_keys p)));
      command "close"
        (pool ^-> Gen.bool @-> returns_or_raises unit)
        Model.close
        (fun (p, sim) raises ->
          sim.close_raises <- raises;
          Fun.protect
            ~finally:(fun () -> sim.close_raises <- false)
            (fun () -> outcome "Fehu.Pool.close" (fun () -> Pool.close p)));
    ]

let a_pool = group "a pool" [ model ]

let refusal fn e = Exn.invalid_arg ~sub:fn e

(* The reset [start] makes of 3 lanes from key 0. *)
let first_reset =
  let ell = Keys.lane (Nx.Rng.key 0) ~lanes:3 in
  Reset (List.map (fun i -> (i, Keys.seed (ell i) ~episode:0)) [ 0; 1; 2 ])

let start =
  group "start"
    [
      cases
        "refuses fewer than 1 lane, a limit below 1 or a batch of keys, before \
         calling the binding"
        ~id:(fun (lanes, limit, batch) ->
          Printf.sprintf "%d lanes, limit %d, %s" lanes limit
            (match batch with
            | None -> "one key"
            | Some 1 -> "a batch of 1 key"
            | Some n -> Printf.sprintf "a batch of %d keys" n))
        [
          (0, 1, None);
          (2, 0, None);
          (2, -3, None);
          (2, 1, Some 2);
          (2, 1, Some 1);
        ]
        (fun (lanes, limit, batch) ->
          let sim = counters lanes in
          let key =
            match batch with
            | None -> Nx.Rng.key 0
            | Some n -> Nx.Rng.split_batch ~n (Nx.Rng.key 0)
          in
          raises_match (refusal "Fehu.Pool.start") (fun () ->
              Pool.start ~limit (binding sim) key);
          equal (list event) [] sim.log);
      cases "closes the binding and raises when its first reset fails"
        ~id:fst
        [
          ( "a reset that raises",
            fun sim ->
              sim.fault <- Some Restart_raises;
              raises (Failure "reset") (fun () ->
                  Pool.start (binding sim) (Nx.Rng.key 0)) );
          ( "a reset of lanes - 1 rows",
            fun sim ->
              let b = binding sim in
              let fewer x = Nx.slice [ Nx.R (0, sim.lanes - 1) ] x in
              let reset mask seeds =
                let o = b.reset mask seeds in
                { count = fewer o.count; tag = fewer o.tag }
              in
              raises_match (refusal "Fehu.Pool.start") (fun () ->
                  Pool.start { b with reset } (Nx.Rng.key 0)) );
          ( "a reset whose count has no axis",
            fun sim ->
              let b = binding sim in
              let reset mask seeds =
                let o = b.reset mask seeds in
                { o with count = Nx.get [ 0 ] o.count }
              in
              raises_match (refusal "Fehu.Pool.start") (fun () ->
                  Pool.start { b with reset } (Nx.Rng.key 0)) );
        ]
        (fun (_, fails) ->
          let sim = counters 3 in
          fails sim;
          equal (list event) [ first_reset; Close ] (List.rev sim.log));
    ]

(* The model's faults break a restart's shapes. Here the restart's
   observation holds two arrays where the step's holds one, so their visits
   differ, which [Nx.Ptree.map2] refuses in its own name. *)
let step =
  group "step"
    [
      test
        "refuses a restart observation whose structure differs from its \
         step's, naming itself, and fails"
        (fun () ->
          let lanes = 2 in
          let arrays n = List.init n (fun _ -> Nx.zeros Nx.float32 [| lanes |]) in
          let resets = ref 0 in
          let b =
            {
              Pool.lanes;
              walk_observation =
                (fun c o -> Nx.Ptree.Walk.list Nx.Ptree.Walk.tensor c o);
              reset =
                (fun _ _ ->
                  incr resets;
                  arrays (if !resets = 1 then 1 else 2));
              step =
                (fun _ ->
                  ( ~observation:(arrays 1),
                    ~reward:(Nx.zeros Nx.float32 [| lanes |]),
                    ~terminated:(Nx.full Nx.bool [| lanes |] true),
                    ~truncated:(Nx.zeros Nx.bool [| lanes |]) ));
              close = ignore;
            }
          in
          let p = Pool.start b (Nx.Rng.key 0) in
          Fun.protect
            ~finally:(fun () -> Pool.close p)
            (fun () ->
              raises_match (refusal "Fehu.Pool.step") (fun () ->
                  Pool.step p (Nx.zeros Nx.int64 [| lanes |]));
              equal ~msg:"restarts" int 2 !resets;
              raises_match (refusal "Fehu.Pool.observation") (fun () ->
                  Pool.observation p)));
    ]

let () = exit (run "Fehu.Pool" [ a_pool; start; step ])
