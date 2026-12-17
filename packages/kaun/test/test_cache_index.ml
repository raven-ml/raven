(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Kaun

(* OCaml's [min_int] and [max_int] stand for int64's extremes. *)
let wide n =
  if n = max_int then Int64.max_int
  else if n = min_int then Int64.min_int
  else Int64.of_int n

let narrow n =
  if n = Int64.max_int then max_int
  else if n = Int64.min_int then min_int
  else Int64.to_int n

let int64s shape a = Nx.create Nx.int64 shape (Array.map wide a)
let floats shape a = Nx.create Nx.float32 shape a
let flat t = Nx.to_array (Nx.reshape [| -1 |] t)
let ints t = Array.map narrow (flat t)
let index_s = Nx.Ptree.v Cache_index.walk
let printed steps = List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) steps
let visits index = printed (Nx.Ptree.visits index_s index)

let at_fields names =
  Nx.Ptree.Path.v (List.map (fun n -> Nx.Ptree.Path.Field n) names)

let refuses fn (_, f) =
  raises_match (Exn.invalid_arg ~sub:("Cache_index." ^ fn ^ ":")) f

let positions_of (reach, every, context) =
  Cache_index.Positions { reach; every; context }

let store_of ?reach ?(every = 1) context =
  Cache_index.Any (positions_of (reach, every, context))

let sequence = Cache_index.Any Cache_index.Sequence

let pool_of (type k) (store : k Cache_index.store) entries :
    ('a, k) Cache_index.pool =
  { Cache_index.entries; store }

(* A pool walked as an array of a fixed dtype, as a layer holds a float32 state
   in a model of another dtype. *)
let fixed c p =
  Nx.Ptree.Walk.under Cache_index.walk_pool Nx.Ptree.Walk.tensor c p

let ints_s a = String.concat " " (Array.to_list (Array.map string_of_int a))

let runs_s runs =
  String.concat " "
    (Array.to_list (Array.map (fun (s, n) -> Printf.sprintf "%d+%d" s n) runs))

let reach_s = function None -> "none" | Some w -> string_of_int w

let reach_gen =
  Gen.(frequency [ (1, constant None); (2, map Option.some (int_range 1 3)) ])

(* [n] addresses: address [k] names slot [shift + k], or is [-1], or names
   [outside], a slot outside its tensor. *)
let addresses_gen ~outside ~shift n =
  let open Gen in
  let code = frequency [ (6, constant 0); (1, constant 1); (1, constant 2) ] in
  map
    (Array.mapi (fun k -> function 0 -> shift + k | 1 -> -1 | _ -> outside))
    (array ~size:(constant n) code)

(* Positions and columns *)

let seq_of_runs runs = Array.fold_left (fun a (_, n) -> max a n) 1 runs

(* Token [i] of lane [b] in a call of [seq] tokens a lane, lane [b] holding the
   run [runs.(b)], [(start, n)], after its padding: padding as any negative
   number, then the run. *)
let run_pos ~seq runs b i =
  let start, n = runs.(b) in
  let pad = seq - n in
  if i < pad then [| -1; -2; min_int |].((b + i) mod 3) else start + i - pad

(* The position column [j] stands at in blocks of [m]: its block's last. *)
let stands m j = (j * m) + m - 1
let within ?reach ~p s = match reach with None -> true | Some w -> s > p - w

(* Whether a token at [p] sees what stands at [s]. *)
let sees_at ?reach ~p s = p >= 0 && s <= p && within ?reach ~p s

(* Whether a lane holding the run [(start, n)] reads a column standing at [s]:
   at or before its last position, and within reach of its first. *)
let reads ?reach (start, n) s =
  n > 0 && s <= start + n - 1 && within ?reach ~p:start s

(* Declaring *)

let slot_counts =
  let lanes batch length = Cache_index.Lanes { batch; length } in
  let counts =
    Cache_index.Counts
      (function
      | Cache_index.Any Cache_index.Sequence -> 7
      | Cache_index.Any (Cache_index.Positions _) -> 11)
  in
  [
    ("lanes: a slot a position", lanes 3 5, store_of 8, 15);
    ("lanes: blocks of 2 over 5 positions", lanes 3 5, store_of ~every:2 8, 9);
    ("lanes: one block of 5 over 5 positions", lanes 2 5, store_of ~every:5 8, 2);
    ("lanes: a length of 0", lanes 2 0, store_of ~every:4 8, 0);
    ("lanes: no lane", lanes 0 5, store_of 8, 0);
    ("lanes: the Sequence store, a slot a lane", lanes 3 5, sequence, 3);
    ("counts: the Positions store's", counts, store_of 8, 11);
    ("counts: the Sequence store's", counts, sequence, 7);
  ]

let test_slot_count (_, size, store, slots) =
  let room = Cache_index.room Nx.Host.on size in
  match store with
  | Cache_index.Any store ->
      let p = Cache_index.pool room Nx.float32 store [| 2 |] in
      equal ~msg:"shape" (array int) [| slots; 2 |] (Nx.shape p.entries);
      equal ~msg:"zeros" (array float_exact)
        (Array.make (2 * slots) 0.)
        (flat p.entries)

let room_refusals =
  let room size () = ignore (Cache_index.room Nx.Host.on size) in
  [
    ("a negative batch", room (Cache_index.Lanes { batch = -1; length = 4 }));
    ("a negative length", room (Cache_index.Lanes { batch = 2; length = -1 }));
  ]

let pool_refusals =
  let lanes = Cache_index.Lanes { batch = 2; length = 4 } in
  let room =
    Cache_index.room ~cut:(fun () ~axis:_ -> Nx.Host.on) Nx.Host.on lanes
  in
  let make ?cut store () =
    match store with
    | Cache_index.Any store ->
        ignore (Cache_index.pool ?cut room Nx.float32 store [| 3 |])
  in
  [
    ("a reach of 0", make (store_of ~reach:0 8));
    ("a negative reach", make (store_of ~reach:(-1) 8));
    ("blocks of 0 positions", make (store_of ~every:0 8));
    ("a context of 0", make (store_of 0));
    ("a cut along the slots", make ~cut:((), 0) sequence);
    ("a cut past the axes", make ~cut:((), 2) sequence);
    ("a negative cut axis", make ~cut:((), -1) sequence);
    ( "a negative count",
      fun () ->
        let room = Cache_index.room Nx.Host.on (Counts (fun _ -> -1)) in
        ignore (Cache_index.pool room Nx.float32 Cache_index.Sequence [| 3 |])
    );
  ]

(* What walk_pool reports, as its .mli lists it. *)
let pool_reports =
  let open Nx.Ptree in
  let entries = Leaf (at_fields [ "entries" ]) in
  let positions = Report (Path.root, Case "Cache_index.Positions") in
  let int name n = Report (at_fields [ name ], Int n) in
  [
    ( "a reach",
      store_of ~reach:3 ~every:2 8,
      [
        positions;
        Report (at_fields [ "reach" ], Present true);
        int "reach" 3;
        int "every" 2;
        int "context" 8;
        entries;
      ] );
    ( "no reach",
      store_of 5,
      [
        positions;
        Report (at_fields [ "reach" ], Present false);
        int "every" 1;
        int "context" 5;
        entries;
      ] );
    ( "the Sequence store",
      sequence,
      [ Report (Path.root, Case "Cache_index.Sequence"); entries ] );
  ]

let test_pool_reports (_, store, expected) =
  let room = Cache_index.room Nx.Host.on (Counts (fun _ -> 2)) in
  match store with
  | Cache_index.Any store ->
      let p = Cache_index.pool room Nx.float32 store [| 3 |] in
      equal (list string) (printed expected)
        (printed (Nx.Ptree.visits (Nx.Ptree.v fixed) p))

(* stores *)

(* A state of every kind of pool, of four dtypes: a float16 Positions pool, up
   to two bool Positions pools, a float64 and an int4 Sequence pool. *)
type 'd state = {
  kv : ('d Nx.float16_t, [ `Positions ]) Cache_index.pool;
  groups : ('d Nx.bool_t, [ `Positions ]) Cache_index.pool list;
  s : ('d Nx.float64_t, [ `Sequence ]) Cache_index.pool;
  tail : ('d Nx.int4_t, [ `Sequence ]) Cache_index.pool;
}

let walk_state c x =
  let open Nx.Ptree.Walk in
  let kv = field c "kv" fixed x.kv in
  let groups = field c "groups" (list fixed) x.groups in
  let s = field c "s" fixed x.s in
  let tail = field c "tail" fixed x.tail in
  { kv; groups; s; tail }

type described = {
  slots : int;
  kv_store : int option * int * int;
  kv_entry : int array;
  group_entries : ((int option * int * int) * int array) list;
  s_entry : int array;
  tail_entry : int array;
}

let pp_store ppf (reach, every, context) =
  Format.fprintf ppf "{reach %s; every %d; context %d}"
    (Option.fold ~none:"None" ~some:string_of_int reach)
    every context

let pp_entry ppf e = Format.fprintf ppf "[%s]" (ints_s e)

let pp_described ppf d =
  Format.fprintf ppf "%d slots, kv %a %a, groups [%s], s %a, tail %a" d.slots
    pp_store d.kv_store pp_entry d.kv_entry
    (String.concat "; "
       (List.map
          (fun (s, e) -> Format.asprintf "%a %a" pp_store s pp_entry e)
          d.group_entries))
    pp_entry d.s_entry pp_entry d.tail_entry

let described_gen =
  let open Gen in
  let store =
    let+ reach = option (int_range 1 9)
    and+ every = int_range 1 4
    and+ context = int_range 1 64 in
    (reach, every, context)
  in
  let entry = array ~size:(int_range 0 2) (int_range 0 5) in
  with_pp pp_described
    (let* kv_store = store in
     (* A group's store is as often the key-value pool's as another. *)
     let group =
       pair (frequency [ (1, constant kv_store); (1, store) ]) entry
     in
     let+ slots = frequency [ (1, constant 0); (2, int_range 1 3) ]
     and+ kv_entry = entry
     and+ group_entries = list ~size:(int_range 0 2) group
     and+ s_entry = entry
     and+ tail_entry = entry in
     { slots; kv_store; kv_entry; group_entries; s_entry; tail_entry })

let any_store =
  Testable.make
    ~pp:(fun ppf -> function
      | Cache_index.Any Cache_index.Sequence ->
          Format.pp_print_string ppf "Sequence"
      | Cache_index.Any (Cache_index.Positions { reach; every; context }) ->
          pp_store ppf (reach, every, context))
    ~equal:( = )

(* [stores] gives each store once, in the walk order of its first array, with
   the sum over its arrays of one entry's bytes, [ceil (elements * bits / 8)] on
   the host. *)
let law_stores d =
  let elements e = Array.fold_left ( * ) 1 e in
  let bytes bits e = ((elements e * bits) + 7) / 8 in
  cover "a state of no slots" (d.slots = 0);
  cover "no group" (d.group_entries = []);
  cover "two groups" (List.length d.group_entries = 2);
  cover "an int4 entry of an odd count" (elements d.tail_entry mod 2 = 1);
  cover "an empty entry" (elements d.kv_entry = 0);
  cover "a Positions store of two arrays"
    (List.exists (fun (s, _) -> s = d.kv_store) d.group_entries);
  cover "two Positions stores"
    (List.exists (fun (s, _) -> s <> d.kv_store) d.group_entries);
  let room = Cache_index.room Nx.Host.on (Counts (fun _ -> d.slots)) in
  let x =
    {
      kv = Cache_index.pool room Nx.float16 (positions_of d.kv_store) d.kv_entry;
      groups =
        List.map
          (fun (s, e) -> Cache_index.pool room Nx.bool (positions_of s) e)
          d.group_entries;
      s = Cache_index.pool room Nx.float64 Cache_index.Sequence d.s_entry;
      tail = Cache_index.pool room Nx.int4 Cache_index.Sequence d.tail_entry;
    }
  in
  let arrays =
    [ (Cache_index.Any (positions_of d.kv_store), bytes 16 d.kv_entry) ]
    @ List.map
        (fun (s, e) -> (Cache_index.Any (positions_of s), bytes 8 e))
        d.group_entries
    @ [ (sequence, bytes 64 d.s_entry); (sequence, bytes 4 d.tail_entry) ]
  in
  let firsts =
    List.fold_left
      (fun acc (s, _) -> if List.mem s acc then acc else acc @ [ s ])
      [] arrays
  in
  let sum s =
    List.fold_left (fun n (s', b) -> if s' = s then n + b else n) 0 arrays
  in
  equal
    (list (pair any_store int))
    (List.map (fun s -> (s, sum s)) firsts)
    (Cache_index.stores (Nx.Ptree.v walk_state) x)

let two =
  lazy
    (Nx.devices
       (List.map
          (fun n -> Result.get_ok (Rig.software n))
          [ "kaun-index-0"; "kaun-index-1" ]))

let placement () =
  Testable.make ~pp:Nx.Placement.pp ~equal:(fun a b -> Nx.Placement.equal a b)

(* Over two devices, a pool cut along an entry's axis takes on the device
   holding most of it the larger of its windows: [n / 2 + n mod 2] of [n]
   ({!Nx.Placement.split}); a pool that declares no cut, or one in a room
   without [cut], is whole on each device. *)
let test_stores_cut () =
  let module Two = (val Lazy.force two : Nx.Devices) in
  let none = Cache_index.Counts (fun _ -> 0) in
  let room =
    Cache_index.room ~cut:(fun () ~axis -> Two.split ~axis) Two.on none
  in
  let uncut = Cache_index.room Two.on none in
  let make ?cut room entry =
    Cache_index.pool ?cut room Nx.float32 (positions_of (None, 1, 8)) entry
  in
  let pools =
    [
      ( "heads, 5 over 2",
        make ~cut:((), 1) room [| 5; 3 |],
        Two.split ~axis:1,
        36 );
      ( "features, 3 over 2",
        make ~cut:((), 2) room [| 5; 3 |],
        Two.split ~axis:2,
        40 );
      ( "one head over 2",
        make ~cut:((), 1) room [| 1; 3 |],
        Two.split ~axis:1,
        12 );
      ("no cut", make room [| 5; 3 |], Two.on, 60);
      ("a room without cut", make ~cut:((), 1) uncut [| 5; 3 |], Two.on, 60);
    ]
  in
  List.iter
    (fun (msg, (p : _ Cache_index.pool), at, _) ->
      equal ~msg (placement ()) at (Nx.placement p.entries))
    pools;
  let s = Nx.Ptree.(v (fun c l -> Walk.list fixed c l)) in
  List.iter
    (fun (msg, p, _, b) ->
      equal ~msg (list int) [ b ] (List.map snd (Cache_index.stores s [ p ])))
    pools

(* A list of no pools, and a record whose only arrays are none. *)
let test_stores_none () =
  let pools = Nx.Ptree.(v (fun c l -> Walk.list fixed c l)) in
  equal (list (pair any_store int)) [] (Cache_index.stores pools []);
  equal (list (pair any_store int)) [] (Cache_index.stores Nx.Ptree.unit ())

let test_stores_outside () =
  let room = Cache_index.room Nx.Host.on (Counts (fun _ -> 1)) in
  let p = Cache_index.pool room Nx.float32 Cache_index.Sequence [| 2 |] in
  let s = Nx.Ptree.(pair (v fixed) tensor) in
  raises (Invalid_argument "Cache_index.stores: the array at 1 is in no pool")
    (fun () -> Cache_index.stores s (p, Nx.zeros Nx.float32 [| 2 |]));
  raises
    (Invalid_argument "Cache_index.stores: the array at the root is in no pool")
    (fun () -> Cache_index.stores Nx.Ptree.tensor (Nx.zeros Nx.float32 [| 2 |]))

(* lanes *)

(* Lanes of a room of [batch] lanes and [length] positions, a store of blocks of
   [block] positions under [reach]: lane [b] holds the run [runs.(b)]. *)
type laned = {
  lanes_n : int;
  room_length : int;
  block : int;
  reach : int option;
  runs : (int * int) array;
  compiled : bool;
}

let pp_laned ppf t =
  Format.fprintf ppf
    "%d lanes of a room of %d positions, blocks of %d, reach %s, runs %s%s"
    t.lanes_n t.room_length t.block (reach_s t.reach) (runs_s t.runs)
    (if t.compiled then ", compiled" else "")

let laned_gen =
  let open Gen in
  with_pp pp_laned
    (let* lanes_n = int_range 1 3 in
     let* room_length = int_range 1 9 in
     let* block = frequency [ (2, constant 1); (3, int_range 2 4) ] in
     let run =
       let* n = frequency [ (1, constant 0); (4, int_range 1 room_length) ] in
       let+ start = int_range 0 (room_length - n) in
       (start, n)
     in
     let+ runs = array ~size:(constant lanes_n) run
     and+ reach = reach_gen
     and+ compiled = bool in
     { lanes_n; room_length; block; reach; runs; compiled })

let extend_s () =
  Nx.Ptree.(
    tensor @-> tensor @-> tensor @-> returns (triple tensor tensor tensor))

(* Lane [b] holds column [j] at slot [b * w + j], [w = ceil (length / m)]: a
   token writes there at the column that stands at its position, in blocks of
   [m] only a block's last token, and padding writes nothing. [seen] is each
   lane's columns, zero where the lane reads none; [sees] where a token sees a
   column. *)
let law_lanes_cells t =
  let batch = t.lanes_n and m = t.block and reach = t.reach in
  let w = (t.room_length + m - 1) / m in
  let seq = seq_of_runs t.runs in
  let some f = Array.exists f t.runs in
  cover "blocks" (m > 1);
  cover "an open last block" (t.room_length mod m <> 0);
  cover "a token closes a block"
    (m > 1
    && some (fun (s, n) ->
        List.exists (fun p -> (p + 1) mod m = 0) (List.init n (( + ) s))));
  cover "a lane of padding" (some (fun (_, n) -> n = 0));
  cover "padding before a lane's tokens" (some (fun (_, n) -> n > 0 && n < seq));
  cover "a token at the room's last position"
    (some (fun (s, n) -> n > 0 && s + n = t.room_length));
  cover "a column out of a lane's reach"
    (some (fun (s, n) ->
         n > 0
         && stands m 0 <= s + n - 1
         && not (reads ?reach (s, n) (stands m 0))));
  cover "compiled" t.compiled;
  if t.compiled then Compiled.here ();
  let room =
    Cache_index.room Nx.Host.on (Lanes { batch; length = t.room_length })
  in
  let store =
    Cache_index.Positions { reach; every = m; context = t.room_length }
  in
  let slots = batch * w in
  let initial = Array.init slots (fun s -> -.float_of_int (s + 1)) in
  let pool = floats [| slots; 1 |] initial in
  let value b i = float_of_int ((b * seq) + i + 1) in
  let values =
    floats [| batch; seq; 1 |]
      (Array.init (batch * seq) (fun k -> value (k / seq) (k mod seq)))
  in
  let pos_at b i = run_pos ~seq t.runs b i in
  let pos =
    int64s [| batch; seq |]
      (Array.init (batch * seq) (fun k -> pos_at (k / seq) (k mod seq)))
  in
  let extend pos values entries =
    let index = Cache_index.lanes room pos in
    let seen, sees, p =
      Cache_index.extend index (pool_of store entries) values
    in
    (seen, sees, p.entries)
  in
  let seen, sees, pool' =
    if t.compiled then Rune.jit (extend_s ()) extend pos values pool
    else extend pos values pool
  in
  let expected = Array.copy initial in
  for b = 0 to batch - 1 do
    for i = 0 to seq - 1 do
      let p = pos_at b i in
      if p >= 0 && (p + 1) mod m = 0 then
        expected.((b * w) + (p / m)) <- value b i
    done
  done;
  equal ~msg:"pool'" (array float_exact) expected (flat pool');
  let expected_seen =
    Array.init (batch * w) (fun k ->
        let b = k / w and j = k mod w in
        if reads ?reach t.runs.(b) (stands m j) then expected.(k) else 0.)
  in
  equal ~msg:"seen" (array float_exact) expected_seen (flat seen);
  let expected_sees =
    Array.init
      (batch * seq * w)
      (fun k ->
        let b = k / (seq * w) and i = k / w mod seq and j = k mod w in
        sees_at ?reach ~p:(pos_at b i) (stands m j))
  in
  equal ~msg:"sees" (array bool) expected_sees (flat sees)

let lanes_refusals =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 4 }) in
  let counts = Cache_index.room Nx.Host.on (Counts (fun _ -> 8)) in
  let lanes room shape a () =
    ignore (Cache_index.lanes room (int64s shape a))
  in
  [
    ("a room of counts", lanes counts [| 2; 1 |] [| 0; 0 |]);
    ("a batch of 3 in a room of 2", lanes room [| 3; 1 |] [| 0; 0; 0 |]);
    ("positions of one axis", lanes room [| 2 |] [| 0; 0 |]);
    ("no token", lanes room [| 2; 0 |] [||]);
  ]

(* A position at or past the room's length raises at a wait: on the host at the
   call, eagerly and compiled. *)
let test_lanes_length () =
  Compiled.here ();
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 4 }) in
  let pos = int64s [| 2; 2 |] [| 2; 3; 0; 4 |] in
  let f pos = Cache_index.positions (Cache_index.lanes room pos) in
  let refused f =
    raises_match (Exn.invalid_arg ~sub:"Cache_index.lanes:") (fun () ->
        ignore (f pos))
  in
  refused f;
  refused (Rune.jit Nx.Ptree.(tensor @-> returns tensor) f)

(* A pool of other slots than the room's raises in every function that reads
   one. *)
let room_slot_refusals =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 4 }) in
  let index = Cache_index.lanes room (int64s [| 2; 1 |] [| 0; 1 |]) in
  let values = Nx.zeros Nx.float32 [| 2; 1; 3 |] in
  let state = pool_of Cache_index.Sequence (Nx.zeros Nx.float32 [| 3; 3 |]) in
  let extend every slots () =
    ignore
      (Cache_index.extend index
         (pool_of
            (positions_of (None, every, 4))
            (Nx.zeros Nx.float32 [| slots; 3 |]))
         values)
  in
  [
    ("extend", "extend", extend 1 9);
    ("extend in blocks of 2", "extend", extend 2 5);
    ("read", "read", fun () -> ignore (Cache_index.read index state));
    ( "write",
      "write",
      fun () ->
        ignore (Cache_index.write index state (Nx.zeros Nx.float32 [| 2; 3 |]))
    );
    ( "recent",
      "recent",
      fun () ->
        ignore
          (Cache_index.recent index
             (pool_of Cache_index.Sequence (Nx.zeros Nx.float32 [| 3; 2; 3 |]))
             values) );
  ]

(* make *)

(* A call of [batch] lanes through make, of a Positions store and the Sequence
   store. The Positions pool has [pslots] slots: row [r]'s cell [j] names slot
   [r * width + j], below 12, and token [t] writes slot [12 + t]; the Sequence
   pool has [sslots]: row [r]'s cell names slot [r] and lane [b] writes slot [4
   + b]. Any address may instead be [-1] or a slot outside its pool, so no two
   targets meet. Lanes name distinct rows, [-1], or one past the tables. *)
let pslots = 28
and sslots = 8
and poutside = 40
and soutside = 20

type made = {
  batch : int;
  m : int;
  reach : int option;
  width : int;
  context : int;
  rows : int;
  row : int array option;
  runs : (int * int) array;
  slack : int;
  cells : int array;
  scells : int array;
  writes : int array;
  swrites : int array;
  sequence_first : bool;
  compiled : bool;
}

let made_seq d = d.slack + seq_of_runs d.runs

let pp_made ppf d =
  Format.fprintf ppf
    "batch %d, blocks of %d, reach %s, width %d, context %d, rows %d, row %s, \
     runs %s, slack %d, cells [%s], state cells [%s], writes [%s], state \
     writes [%s]%s%s"
    d.batch d.m (reach_s d.reach) d.width d.context d.rows
    (Option.fold ~none:"none" ~some:(fun r -> "[" ^ ints_s r ^ "]") d.row)
    (runs_s d.runs) d.slack (ints_s d.cells) (ints_s d.scells) (ints_s d.writes)
    (ints_s d.swrites)
    (if d.sequence_first then ", the Sequence store first" else "")
    (if d.compiled then ", compiled" else "")

let made_gen =
  let open Gen in
  with_pp pp_made
    (let* batch = int_range 1 3 in
     let* m = frequency [ (3, constant 1); (2, int_range 2 3) ] in
     let* width = int_range 1 4 in
     let* extra = int_range 0 (m + 2) in
     let context = ((width - 1) * m) + 1 + extra in
     let* with_row = bool in
     let* rows = if with_row then int_range batch 3 else constant batch in
     let* row =
       if not with_row then constant None
       else
         let+ order = permutation (List.init rows Fun.id)
         and+ lost =
           array ~size:(constant batch)
             (frequency
                [
                  (4, constant None); (1, map Option.some (of_list [ -1; rows ]));
                ])
         in
         Some
           (Array.mapi
              (fun b l -> Option.value l ~default:(List.nth order b))
              lost)
     in
     let run =
       let* n =
         frequency [ (1, constant 0); (4, int_range 1 (min 4 (width * m))) ]
       in
       let+ start = int_range 0 ((width * m) - n) in
       (start, n)
     in
     let* runs = array ~size:(constant batch) run in
     let* slack = int_range 0 1 in
     let seq = slack + seq_of_runs runs in
     let+ cells = addresses_gen ~outside:poutside ~shift:0 (rows * width)
     and+ scells = addresses_gen ~outside:soutside ~shift:0 rows
     and+ writes = addresses_gen ~outside:poutside ~shift:12 (batch * seq)
     and+ swrites = addresses_gen ~outside:soutside ~shift:4 batch
     and+ reach = reach_gen
     and+ sequence_first = bool
     and+ compiled = bool in
     {
       batch;
       m;
       reach;
       width;
       context;
       rows;
       row;
       runs;
       slack;
       cells;
       scells;
       writes;
       swrites;
       sequence_first;
       compiled;
     })

let pinitial k = -.float_of_int (k + 1)
let sinitial k = float_of_int (1000 + k)
let pvalue t = float_of_int (t + 1)
let uvalue k = float_of_int (500 + k)

(* What make, extend, read and write give for [d], as the .mli states them. *)
let model_made d =
  let seq = made_seq d and w = d.width and m = d.m and reach = d.reach in
  let lane_row b = match d.row with Some r -> r.(b) | None -> b in
  let valid b = lane_row b >= 0 && lane_row b < d.rows in
  let run b = if valid b then d.runs.(b) else (0, 0) in
  let pos b i = if valid b then run_pos ~seq d.runs b i else -1 in
  let table = Array.copy d.cells and pool = Array.init pslots pinitial in
  for b = 0 to d.batch - 1 do
    for i = 0 to seq - 1 do
      let p = pos b i and slot = d.writes.((b * seq) + i) in
      if p >= 0 && (p + 1) mod m = 0 && slot >= 0 then begin
        table.((lane_row b * w) + (p / m)) <- slot;
        if slot < pslots then pool.(slot) <- pvalue ((b * seq) + i)
      end
    done
  done;
  let cell b j = table.((lane_row b * w) + j) in
  let named b j = cell b j >= 0 && cell b j < pslots in
  let seen =
    Array.init (d.batch * w) (fun k ->
        let b = k / w and j = k mod w in
        if reads ?reach (run b) (stands m j) && named b j then pool.(cell b j)
        else 0.)
  in
  (* [None] where the .mli leaves [sees] open: a column whose cell names no slot
     of the pool. *)
  let sees =
    Array.init
      (d.batch * seq * w)
      (fun k ->
        let b = k / (seq * w) and i = k / w mod seq and j = k mod w in
        let s = sees_at ?reach ~p:(pos b i) (stands m j) in
        if s && not (named b j) then None else Some s)
  in
  let stable = Array.copy d.scells
  and spool = Array.init (sslots * 2) sinitial in
  let read =
    Array.init (d.batch * 2) (fun k ->
        let b = k / 2 in
        let start, n = run b in
        if n > 0 && start > 0 then
          let c = d.scells.(lane_row b) in
          if c >= 0 && c < sslots then spool.((c * 2) + (k mod 2)) else 0.
        else 0.)
  in
  for b = 0 to d.batch - 1 do
    let _, n = run b and slot = d.swrites.(b) in
    if n > 0 && slot >= 0 then begin
      stable.(lane_row b) <- slot;
      if slot < sslots then begin
        spool.(slot * 2) <- uvalue (b * 2);
        spool.((slot * 2) + 1) <- uvalue ((b * 2) + 1)
      end
    end
  done;
  (table, stable, seen, sees, pool, read, spool)

let made_s () =
  Nx.Ptree.(
    option tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
    @-> tensor @-> tensor @-> tensor @-> tensor
    @-> returns
          (triple (pair tensor tensor)
             (triple tensor tensor tensor)
             (pair tensor tensor)))

let run_made d =
  let seq = made_seq d and batch = d.batch in
  let pos =
    int64s [| batch; seq |]
      (Array.init (batch * seq) (fun k ->
           run_pos ~seq d.runs (k / seq) (k mod seq)))
  in
  let row = Option.map (int64s [| batch |]) d.row in
  let pstore =
    Cache_index.Positions { reach = d.reach; every = d.m; context = d.context }
  in
  let step row pos ptable pwrites stable swrites values pentries sentries u =
    let stores =
      [ (Cache_index.Any pstore, ptable, pwrites); (sequence, stable, swrites) ]
    in
    let order l = if d.sequence_first then List.rev l else l in
    let index, tables = Cache_index.make ?row ~pos (order stores) in
    let ptable', stable' =
      match order tables with
      | [ p; s ] -> (p, s)
      | l -> failf "make gave %d tables for 2 stores" (List.length l)
    in
    let seen, sees, p' =
      Cache_index.extend index (pool_of pstore pentries) values
    in
    let s = pool_of Cache_index.Sequence sentries in
    let r = Cache_index.read index s in
    let s' = Cache_index.write index s u in
    ((ptable', stable'), (seen, sees, p'.entries), (r, s'.entries))
  in
  let step = if d.compiled then Rune.jit (made_s ()) step else step in
  step row pos
    (int64s [| d.rows; d.width |] d.cells)
    (int64s [| batch; seq |] d.writes)
    (int64s [| d.rows; 1 |] d.scells)
    (int64s [| batch; 1 |] d.swrites)
    (floats [| batch; seq; 1 |] (Array.init (batch * seq) pvalue))
    (floats [| pslots; 1 |] (Array.init pslots pinitial))
    (floats [| sslots; 2 |] (Array.init (sslots * 2) sinitial))
    (floats [| batch; 2 |] (Array.init (batch * 2) uvalue))

(* make names each written slot in its table, extend reads each lane's columns
   through it, and read and write a lane's state at its cell before the call and
   at the slot the call names. *)
let law_made d =
  let seq = made_seq d in
  let lane_row b = match d.row with Some r -> r.(b) | None -> b in
  let valid b = lane_row b >= 0 && lane_row b < d.rows in
  let some f = List.exists f (List.init d.batch Fun.id) in
  let fed b = valid b && snd d.runs.(b) > 0 in
  let closing b =
    let start, n = d.runs.(b) in
    List.filter
      (fun i ->
        let p = run_pos ~seq d.runs b i in
        i >= seq - n && p >= start && (p + 1) mod d.m = 0)
      (List.init seq Fun.id)
  in
  let closed b f =
    fed b && List.exists (fun i -> f d.writes.((b * seq) + i)) (closing b)
  in
  cover "blocks" (d.m > 1);
  cover "a reach" (Option.is_some d.reach);
  cover "a table narrower than its store's columns"
    (d.width < (d.context + d.m - 1) / d.m);
  cover "a lane of padding beside a fed lane"
    (some (fun b -> not (fed b)) && some fed);
  cover "padding before a lane's tokens"
    (some (fun b -> fed b && snd d.runs.(b) < seq));
  cover "a lane names a row outside the tables" (some (fun b -> not (valid b)));
  cover "a lane reads another row than its own"
    (some (fun b -> valid b && lane_row b <> b));
  cover "a token writes a slot"
    (some (fun b -> closed b (fun s -> s >= 0 && s < pslots)));
  cover "a token writes at -1" (some (fun b -> closed b (fun s -> s = -1)));
  cover "a token writes outside the pool"
    (some (fun b -> closed b (fun s -> s >= pslots)));
  cover "a lane carries a Sequence state"
    (some (fun b ->
         fed b
         && fst d.runs.(b) > 0
         && d.scells.(lane_row b) >= 0
         && d.scells.(lane_row b) < sslots));
  cover "a lane starts its sequence at 0"
    (some (fun b -> fed b && fst d.runs.(b) = 0));
  cover "the Sequence store first" d.sequence_first;
  cover "compiled" d.compiled;
  if d.compiled then Compiled.here ();
  let table, stable, seen, sees, pool, read, spool = model_made d in
  cover "a lane reads a column whose cell is -1"
    (some (fun b ->
         valid b
         && List.exists
              (fun j ->
                reads ?reach:d.reach d.runs.(b) (stands d.m j)
                && table.((lane_row b * d.width) + j) = -1)
              (List.init d.width Fun.id)));
  let (ptable', stable'), (seen', sees', pool'), (read', spool') = run_made d in
  equal ~msg:"the Positions table" (array int) table (ints ptable');
  equal ~msg:"the Sequence table" (array int) stable (ints stable');
  equal ~msg:"pool'" (array float_exact) pool (flat pool');
  equal ~msg:"seen" (array float_exact) seen (flat seen');
  let sees' = flat sees' in
  equal ~msg:"sees" (array bool)
    (Array.mapi (fun k s -> Option.value s ~default:sees'.(k)) sees)
    sees';
  equal ~msg:"read" (array float_exact) read (flat read');
  equal ~msg:"write" (array float_exact) spool (flat spool')

(* Lanes 0 and 1 name row 0 and hold positions 0-1 and 2-3 of one sequence: lane
   1 sees lane 0's tokens as in one lane. *)
let test_made_shared_row () =
  let store = positions_of (None, 1, 4) in
  let index, tables =
    Cache_index.make
      ~row:(int64s [| 2 |] [| 0; 0 |])
      ~pos:(int64s [| 2; 2 |] [| 0; 1; 2; 3 |])
      [
        ( Cache_index.Any store,
          int64s [| 1; 4 |] [| -1; -1; -1; -1 |],
          int64s [| 2; 2 |] [| 3; 2; 1; 0 |] );
      ]
  in
  equal ~msg:"table"
    (list (array int))
    [ [| 3; 2; 1; 0 |] ]
    (List.map ints tables);
  let seen, sees, _ =
    Cache_index.extend index
      (pool_of store (Nx.zeros Nx.float32 [| 4; 1 |]))
      (floats [| 2; 2; 1 |] [| 1.; 2.; 3.; 4. |])
  in
  equal ~msg:"seen" (array float_exact)
    [| 1.; 2.; 0.; 0.; 1.; 2.; 3.; 4. |]
    (flat seen);
  let t = true and f = false in
  equal ~msg:"sees" (array bool)
    [| t; f; f; f; t; t; f; f; t; t; t; f; t; t; t; t |]
    (flat sees)

(* Without [row], lane [b] reads row [b]: of three rows, lanes 0 and 1 write
   rows 0 and 1 and leave row 2; of one row, lane 1 has none and is padding. *)
let test_made_default_row () =
  let store = positions_of (None, 1, 2) in
  let pos = int64s [| 2; 2 |] [| 0; 1; 0; 1 |] in
  let slots = int64s [| 2; 2 |] [| 0; 1; 2; 3 |] in
  let make rows =
    Cache_index.make ~pos
      [
        ( Cache_index.Any store,
          int64s [| rows; 2 |] (Array.make (2 * rows) (-1)),
          slots );
      ]
  in
  let _, tables = make 3 in
  equal ~msg:"of three rows"
    (list (array int))
    [ [| 0; 1; 2; 3; -1; -1 |] ]
    (List.map ints tables);
  let index, tables = make 1 in
  equal ~msg:"of one row" (list (array int)) [ [| 0; 1 |] ] (List.map ints tables);
  equal ~msg:"positions" (array int) [| 0; 1; -1; -1 |]
    (ints (Cache_index.positions index))

let make_refusals =
  let pos = int64s [| 2; 1 |] [| 0; 1 |] in
  let table = int64s [| 2; 4 |] (Array.init 8 Fun.id) in
  let slots = int64s [| 2; 1 |] [| 0; 1 |] in
  let p = store_of 4 in
  let make ?row ?sees ?(pos = pos) stores () =
    ignore (Cache_index.make ?row ?sees ~pos stores)
  in
  let pair = int64s [| 2; 2 |] [| 0; 1; 2; 3 |] in
  [
    ( "positions of one axis",
      make ~pos:(int64s [| 2 |] [| 0; 1 |]) [ (p, table, slots) ] );
    ( "no token",
      make ~pos:(int64s [| 2; 0 |] [||]) [ (p, table, int64s [| 2; 0 |] [||]) ]
    );
    ("slots of another shape", make [ (p, table, pair) ]);
    ( "Sequence slots of a token each",
      make ~pos:(int64s [| 2; 2 |] [| 0; 1; 0; 1 |]) [ (sequence, slots, pair) ]
    );
    ( "tables of other rows",
      make
        ~row:(int64s [| 2 |] [| 0; 1 |])
        [
          (p, table, slots);
          (store_of 8, int64s [| 3; 8 |] (Array.make 24 0), slots);
        ] );
    ( "a row of another batch",
      make ~row:(int64s [| 3 |] [| 0; 1; 0 |]) [ (p, table, slots) ] );
    ( "sees of another shape",
      make ~sees:(Nx.ones Nx.bool [| 2; 1; 2 |]) [ (p, table, slots) ] );
    ("a store twice", make [ (p, table, slots); (p, table, slots) ]);
    ( "a table wider than its store's columns",
      make [ (store_of ~every:2 6, table, slots) ] );
    ("a Sequence table of two columns", make [ (sequence, pair, slots) ]);
  ]

(* What make refuses at a wait: on the host at the call, eagerly and
   compiled. *)
let make_waits =
  let table every width =
    ( store_of ~every (width * every),
      int64s [| 2; width |] (Array.init (2 * width) Fun.id) )
  in
  let one_row = int64s [| 2 |] [| 0; 0 |] in
  [
    ("a token's column at its table's width", None, [| 0; 4 |], [ table 1 4 ]);
    ("a block's column past its table's width", None, [| 0; 9 |], [ table 2 4 ]);
    ( "two lanes with tokens name one row beside a store in blocks",
      Some one_row,
      [| 1; 3 |],
      [ table 2 4 ] );
    ( "two lanes with tokens name one row beside the Sequence store",
      Some one_row,
      [| 1; 3 |],
      [ table 1 4; (sequence, int64s [| 2; 1 |] [| 0; 1 |]) ] );
  ]

let test_make_wait (_, row, pos, stores) =
  Compiled.here ();
  let slots = int64s [| 2; 1 |] [| 0; 1 |] in
  let f row pos =
    let stores =
      List.map (fun (store, table) -> (store, table, slots)) stores
    in
    Cache_index.positions (fst (Cache_index.make ?row ~pos stores))
  in
  let pos = int64s [| 2; 1 |] pos in
  let refused f =
    raises_match (Exn.invalid_arg ~sub:"Cache_index.make:") (fun () ->
        ignore (f row pos))
  in
  refused f;
  refused (Rune.jit Nx.Ptree.(option tensor @-> tensor @-> returns tensor) f)

(* Trees *)

(* Two lanes of four tokens, a tree each after its padding: [parents.(k)] is
   [-1] for a root, else the token before it that it continues; token [k] stands
   at [least] plus its depth. Row [b]'s cell [j] names slot [8b + j] of 24,
   token [t] writes slot [16 + t]; either may be [-1] or outside the pool. *)
type tree = { least : int; parents : int array }

type treed = {
  reach : int option;
  trees : tree array;
  cells : int array;
  writes : int array;
  compiled : bool;
}

let tree_seq = 4
and tree_width = 8
and tree_slots = 24

let pp_treed ppf t =
  Format.fprintf ppf "reach %s, trees %s, cells [%s], writes [%s]%s"
    (reach_s t.reach)
    (String.concat " | "
       (Array.to_list
          (Array.map
             (fun l -> Printf.sprintf "from %d [%s]" l.least (ints_s l.parents))
             t.trees)))
    (ints_s t.cells) (ints_s t.writes)
    (if t.compiled then ", compiled" else "")

let treed_gen =
  let open Gen in
  let tree =
    let+ least = int_range 0 4
    and+ n = frequency [ (1, constant 0); (4, int_range 1 tree_seq) ]
    and+ raw = array ~size:(constant tree_seq) (int_range 0 100) in
    let pad = tree_seq - n in
    {
      least;
      parents =
        Array.init n (fun k ->
            let v = raw.(k) mod (k + 1) in
            if v = k then -1 else pad + v);
    }
  in
  with_pp pp_treed
    (let+ reach = reach_gen
     and+ trees = array ~size:(constant 2) tree
     and+ cells = addresses_gen ~outside:poutside ~shift:0 (2 * tree_width)
     and+ writes = addresses_gen ~outside:poutside ~shift:16 (2 * tree_seq)
     and+ compiled = bool in
     { reach; trees; cells; writes; compiled })

let tree_pad l = tree_seq - Array.length l.parents

(* Token [i]'s position in [l], [-1] for padding. *)
let tree_token l i =
  let pad = tree_pad l in
  let rec depth k =
    if l.parents.(k) < 0 then 0 else 1 + depth (l.parents.(k) - pad)
  in
  if i < pad then -1 else l.least + depth (i - pad)

(* Whether token [j] is token [i] or one of its ancestors. *)
let ancestor l i j =
  let pad = tree_pad l in
  let rec up k =
    k = j || (l.parents.(k - pad) >= 0 && up l.parents.(k - pad))
  in
  i >= pad && up i

(* In a tree, extend reads each lane's table before its least position, then the
   call's tokens at their slots; a token sees the columns before the least
   position and the tokens [sees] relates it to, within reach; the tables come
   back as given. *)
let law_tree t =
  let reach = t.reach and n = tree_seq and w = tree_width in
  let width = w + n in
  let lane b = t.trees.(b) in
  let pos b i = tree_token (lane b) i in
  cover "a lane of padding" (Array.exists (fun l -> l.parents = [||]) t.trees);
  cover "a token that branches off before the token ahead of it"
    (Array.exists
       (fun l ->
         let pad = tree_pad l in
         Array.exists
           (fun k -> k > 0 && l.parents.(k) <> pad + k - 1)
           (Array.init (Array.length l.parents) Fun.id))
       t.trees);
  cover "a reach" (Option.is_some reach);
  cover "compiled" t.compiled;
  if t.compiled then Compiled.here ();
  let named s = s >= 0 && s < tree_slots in
  let pool = Array.init tree_slots pinitial in
  for b = 0 to 1 do
    for i = 0 to n - 1 do
      let s = t.writes.((b * n) + i) in
      if pos b i >= 0 && named s then pool.(s) <- pvalue ((b * n) + i)
    done
  done;
  let least b = (lane b).least and fed b = (lane b).parents <> [||] in
  let cell b j = t.cells.((b * w) + j) and slot b i = t.writes.((b * n) + i) in
  let seen =
    Array.init (2 * width) (fun k ->
        let b = k / width and c = k mod width in
        if c < w then
          if
            fed b
            && c < least b
            && within ?reach ~p:(least b) c
            && named (cell b c)
          then pool.(cell b c)
          else 0.
        else if pos b (c - w) >= 0 && named (slot b (c - w)) then
          pool.(slot b (c - w))
        else 0.)
  in
  (* [None] where the .mli leaves [sees] open: a column whose address names no
     slot of the pool. *)
  let sees =
    Array.init
      (2 * n * width)
      (fun k ->
        let b = k / (n * width) and i = k / width mod n and c = k mod width in
        let p = pos b i in
        let s, held =
          if c < w then (c < least b && sees_at ?reach ~p c, named (cell b c))
          else
            let j = c - w in
            ( ancestor (lane b) i j && sees_at ?reach ~p (pos b j),
              named (slot b j) )
        in
        if s && not held then None else Some s)
  in
  let pos_t =
    int64s [| 2; n |] (Array.init (2 * n) (fun k -> pos (k / n) (k mod n)))
  in
  let tree_sees =
    Nx.create Nx.bool [| 2; n; n |]
      (Array.init
         (2 * n * n)
         (fun k -> ancestor (lane (k / (n * n))) (k / n mod n) (k mod n)))
  in
  let store = positions_of (reach, 1, w) in
  let step pos sees table writes values entries =
    let index, tables =
      Cache_index.make ~sees ~pos [ (Cache_index.Any store, table, writes) ]
    in
    let seen, sees, p' =
      Cache_index.extend index (pool_of store entries) values
    in
    (tables, (seen, sees, p'.entries))
  in
  let step =
    if t.compiled then
      Rune.jit
        Nx.Ptree.(
          tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
          @-> returns (pair (list tensor) (triple tensor tensor tensor)))
        step
    else step
  in
  let tables, (seen', sees', pool') =
    step pos_t tree_sees
      (int64s [| 2; w |] t.cells)
      (int64s [| 2; n |] t.writes)
      (floats [| 2; n; 1 |] (Array.init (2 * n) pvalue))
      (floats [| tree_slots; 1 |] (Array.init tree_slots pinitial))
  in
  equal ~msg:"the table, as given"
    (list (array int))
    [ t.cells ] (List.map ints tables);
  equal ~msg:"pool'" (array float_exact) pool (flat pool');
  equal ~msg:"seen" (array float_exact) seen (flat seen');
  let sees' = flat sees' in
  equal ~msg:"sees" (array bool)
    (Array.mapi (fun k s -> Option.value s ~default:sees'.(k)) sees)
    sees'

(* What a tree refuses: a store in blocks and the Sequence store. *)
let tree_refusals =
  let pos = int64s [| 1; 2 |] [| 3; 4 |] in
  let sees = Nx.ones Nx.bool [| 1; 2; 2 |] in
  let blocks = positions_of (None, 2, 8) in
  let index =
    fst
      (Cache_index.make ~sees ~pos
         [
           ( Cache_index.Any blocks,
             int64s [| 1; 4 |] [| 0; 1; 2; 3 |],
             int64s [| 1; 2 |] [| 4; 5 |] );
           (sequence, int64s [| 1; 1 |] [| 0 |], int64s [| 1; 1 |] [| 1 |]);
         ])
  in
  let f32 shape = Nx.zeros Nx.float32 shape in
  let state = pool_of Cache_index.Sequence (f32 [| 2; 3 |]) in
  [
    ( "extend",
      "extend for a store in blocks",
      fun () ->
        ignore
          (Cache_index.extend index
             (pool_of blocks (f32 [| 6; 3 |]))
             (f32 [| 1; 2; 3 |])) );
    ("read", "read", fun () -> ignore (Cache_index.read index state));
    ( "write",
      "write",
      fun () -> ignore (Cache_index.write index state (f32 [| 1; 3 |])) );
    ( "recent",
      "recent",
      fun () ->
        ignore
          (Cache_index.recent index
             (pool_of Cache_index.Sequence (f32 [| 2; 2; 3 |]))
             (f32 [| 1; 2; 3 |])) );
  ]

(* whole and packed *)

let test_whole_positions () =
  let index, _ = Cache_index.whole (Nx.zeros Nx.float32 [| 2; 3; 4 |]) in
  equal (array int) [| 0; 1; 2; 0; 1; 2 |] (ints (Cache_index.positions index))

(* A whole index over two lanes of three tokens, lane [b]'s token [i] holding
   [10 b + i + 1]: each token reads its lane's tokens at or before it, within
   reach; in blocks of 2 a block is read from its closing token, and the open
   last block from none. The room holds no slot. *)
let whole_reads =
  let t = true and f = false in
  [
    ( "every position",
      (None, 1),
      [| 1.; 2.; 3.; 11.; 12.; 13. |],
      [| t; f; f; t; t; f; t; t; t |] );
    ( "a reach of 2",
      (Some 2, 1),
      [| 1.; 2.; 3.; 11.; 12.; 13. |],
      [| t; f; f; t; t; f; f; t; t |] );
    ("blocks of 2", (None, 2), [| 2.; 0.; 12.; 0. |], [| f; f; t; f; t; f |]);
  ]

let test_whole_read (_, (reach, every), seen, sees) =
  let x = floats [| 2; 3; 1 |] [| 1.; 2.; 3.; 11.; 12.; 13. |] in
  let index, room = Cache_index.whole x in
  let p =
    Cache_index.pool room Nx.float32 (positions_of (reach, every, 8)) [| 1 |]
  in
  equal ~msg:"no slot" (array int) [| 0; 1 |] (Nx.shape p.entries);
  let seen', sees', p' = Cache_index.extend index p x in
  equal ~msg:"seen" (array float_exact) seen (flat seen');
  equal ~msg:"sees" (array bool) (Array.append sees sees) (flat sees');
  equal ~msg:"p'" (array int) [| 0; 1 |] (Nx.shape p'.entries)

(* whole's index and room, and packed's room, lie beside their argument: whole
   on each device of its placement. *)
let test_beside () =
  let module Two = (val Lazy.force two : Nx.Devices) in
  let x = Nx.zeros_at (Two.split ~axis:0) Nx.float32 [| 2; 3 |] in
  let pos = Nx.zeros_at (Two.split ~axis:0) Nx.int64 [| 2; 3 |] in
  let pool room =
    Cache_index.pool room Nx.float32 Cache_index.Sequence [| 2 |]
  in
  let index, room = Cache_index.whole x in
  equal ~msg:"whole: positions" (placement ()) (Nx.beside x)
    (Nx.placement (Cache_index.positions index));
  equal ~msg:"whole: a pool" (placement ()) (Nx.beside x)
    (Nx.placement (pool room).entries);
  let _, room = Cache_index.packed pos in
  equal ~msg:"packed: a pool" (placement ()) (Nx.beside pos)
    (Nx.placement (pool room).entries)

let whole_refusals =
  let whole shape () = ignore (Cache_index.whole (Nx.zeros Nx.float32 shape)) in
  [
    ("one axis", whole [| 3 |]);
    ("no lane", whole [| 0; 3 |]);
    ("no token", whole [| 2; 0 |]);
  ]

(* One lane of three sequences, the last two tokens padding as any negative
   number: token [i] reads the tokens [j <= i] of its sequence. *)
let packed_pos = [| 0; 1; 2; 0; 1; 0; -2; min_int |]

let test_packed () =
  let n = Array.length packed_pos in
  let index, room = Cache_index.packed (int64s [| 1; n |] packed_pos) in
  let pos = Array.map (fun p -> max p (-1)) packed_pos in
  equal ~msg:"positions" (array int) pos (ints (Cache_index.positions index));
  List.iter
    (fun reach ->
      let msg s = Printf.sprintf "reach %s: %s" (reach_s reach) s in
      let p =
        Cache_index.pool room Nx.float32 (positions_of (reach, 1, 8)) [| 1 |]
      in
      let x =
        floats [| 1; n; 1 |] (Array.init n (fun i -> float_of_int (i + 1)))
      in
      let seen, sees, _ = Cache_index.extend index p x in
      equal ~msg:(msg "seen") (array float_exact) (flat x) (flat seen);
      let expected =
        Array.init (n * n) (fun k ->
            let i = k / n and j = k mod n in
            pos.(j) >= 0
            && j - pos.(j) = i - pos.(i)
            && sees_at ?reach ~p:pos.(i) pos.(j))
      in
      equal ~msg:(msg "sees") (array bool) expected (flat sees))
    [ None; Some 2 ]

let packed_refusals =
  let packed shape a () = ignore (Cache_index.packed (int64s shape a)) in
  let index, room = Cache_index.packed (int64s [| 1; 2 |] [| 0; 1 |]) in
  let values = Nx.zeros Nx.float32 [| 1; 2; 1 |] in
  [
    ("positions of one axis", "packed", packed [| 2 |] [| 0; 1 |]);
    ("no lane", "packed", packed [| 0; 2 |] [||]);
    ("no token", "packed", packed [| 2; 0 |] [||]);
    ( "extend for a store in blocks",
      "extend",
      fun () ->
        ignore
          (Cache_index.extend index
             (Cache_index.pool room Nx.float32
                (positions_of (None, 2, 8))
                [| 1 |])
             values) );
    ( "recent",
      "recent",
      fun () ->
        ignore
          (Cache_index.recent index
             (Cache_index.pool room Nx.float32 Cache_index.Sequence [| 2; 1 |])
             values) );
  ]

(* positions *)

let positions_rows =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 1; length = 8 }) in
  let pos = int64s [| 1; 4 |] [| -1; -7; min_int; 3 |] in
  let expected = [| -1; -1; -1; 3 |] in
  [
    ("lanes", Cache_index.lanes room pos, expected);
    ("packed", fst (Cache_index.packed pos), expected);
    ( "make",
      fst
        (Cache_index.make ~pos
           [
             ( store_of 8,
               int64s [| 1; 8 |] (Array.init 8 Fun.id),
               int64s [| 1; 4 |] [| 0; 1; 2; 3 |] );
           ]),
      expected );
  ]

let test_positions (_, index, expected) =
  equal (array int) expected (ints (Cache_index.positions index))

(* extend *)

let extend_refusals =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 4 }) in
  let pos = int64s [| 2; 1 |] [| 0; 1 |] in
  let lanes = Cache_index.lanes room pos in
  let p =
    Cache_index.pool room Nx.float32 (positions_of (None, 1, 4)) [| 3 |]
  in
  let made =
    fst
      (Cache_index.make ~pos
         [ (store_of 8, int64s [| 2; 8 |] (Array.init 16 Fun.id), pos) ])
  in
  let extend index shape () =
    ignore (Cache_index.extend index p (Nx.zeros Nx.float32 shape))
  in
  [
    ("values of another entry", extend lanes [| 2; 1; 4 |]);
    ("values of another seq", extend lanes [| 2; 2; 3 |]);
    ("values of another rank", extend lanes [| 2; 1 |]);
    ("an index of make without the store", extend made [| 2; 1; 3 |]);
  ]

(* walk *)

let lanes_index ~length pos =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length }) in
  Cache_index.lanes room (int64s [| 2; 1 |] pos)

(* An index of make over two lanes of one token, each store's table two rows of
   its store's columns or 4. *)
let made_index ?row ?sees stores =
  let width (Cache_index.Any s) =
    match s with Cache_index.Sequence -> 1 | Positions _ -> 4
  in
  fst
    (Cache_index.make ?row ?sees
       ~pos:(int64s [| 2; 1 |] [| 0; 1 |])
       (List.map
          (fun store ->
            let w = width store in
            ( store,
              int64s [| 2; w |] (Array.init (2 * w) Fun.id),
              int64s [| 2; 1 |] [| 0; 1 |] ))
          stores))

(* Indices a program tells apart, which their reports must tell apart. *)
let differing =
  let kv = store_of 4 and blocks = store_of ~every:2 8 in
  let lanes length = lanes_index ~length [| 0; 1 |] in
  [
    ("another length", fun () -> (lanes 4, lanes 5));
    ( "whole or packed",
      fun () ->
        ( fst (Cache_index.whole (Nx.zeros Nx.float32 [| 2; 1 |])),
          fst (Cache_index.packed (int64s [| 2; 1 |] [| 0; 0 |])) ) );
    ("lanes or make", fun () -> (lanes 4, made_index [ kv ]));
    ("another store", fun () -> (made_index [ kv ], made_index [ blocks ]));
    ( "stores in another order",
      fun () -> (made_index [ kv; sequence ], made_index [ sequence; kv ]) );
    ( "a row",
      fun () ->
        (made_index [ kv ], made_index ~row:(int64s [| 2 |] [| 1; 0 |]) [ kv ])
    );
    ( "a tree",
      fun () ->
        ( made_index [ kv ],
          made_index ~sees:(Nx.ones Nx.bool [| 2; 1; 1 |]) [ kv ] ) );
  ]

let test_differing (_, make) =
  let a, b = make () in
  not_equal (list string) (visits a) (visits b)

(* Indices of other positions, tables and slots, which one program serves. *)
let agreeing =
  let kv = store_of 4 in
  [
    ( "lanes at other positions",
      fun () ->
        (lanes_index ~length:4 [| 0; 1 |], lanes_index ~length:4 [| 3; -1 |]) );
    ( "whole of other values",
      fun () ->
        ( fst (Cache_index.whole (Nx.zeros Nx.float32 [| 2; 3 |])),
          fst (Cache_index.whole (Nx.ones Nx.float32 [| 2; 3 |])) ) );
    ( "make of other positions, tables and slots",
      fun () ->
        ( made_index [ kv; sequence ],
          fst
            (Cache_index.make
               ~pos:(int64s [| 2; 1 |] [| 3; -1 |])
               [
                 ( kv,
                   int64s [| 2; 4 |] (Array.make 8 (-1)),
                   int64s [| 2; 1 |] [| 5; 6 |] );
                 ( sequence,
                   int64s [| 2; 1 |] [| 7; 8 |],
                   int64s [| 2; 1 |] [| 2; 3 |] );
               ]) ) );
  ]

let test_agreeing (_, make) =
  let a, b = make () in
  equal (list string) (visits a) (visits b)

let test_made_stores () =
  let a = store_of ~reach:2 ~every:2 8 and b = store_of 4 in
  in_order
    ~subs:
      [
        "stores.0.store.reach: int 2";
        "stores.1.store: case \"Cache_index.Sequence\"";
        "stores.2.store.context: int 4";
      ]
    (String.concat "\n" (visits (made_index [ a; sequence; b ])))

let round_trips =
  [
    ("lanes", fun () -> lanes_index ~length:4 [| 0; 3 |]);
    ("whole", fun () -> fst (Cache_index.whole (Nx.zeros Nx.float32 [| 2; 3 |])));
    ( "packed",
      fun () -> fst (Cache_index.packed (int64s [| 1; 3 |] [| 0; 1; 0 |])) );
    ( "make with a row",
      fun () ->
        made_index ~row:(int64s [| 2 |] [| 1; 0 |]) [ store_of 4; sequence ] );
    ( "a tree",
      fun () -> made_index ~sees:(Nx.ones Nx.bool [| 2; 1; 1 |]) [ store_of 4 ]
    );
  ]

let leaves_of index =
  List.map
    (fun (Nx.P x) -> Nx.to_array (Nx.cast Nx.float64 x))
    (fst (Nx.Ptree.flatten index_s index))

let test_round_trip (_, make) =
  let index = make () in
  let tensors, _ = Nx.Ptree.flatten index_s index in
  let copy =
    Nx.Ptree.rebuild index_s ~like:index
      (List.map (fun (Nx.P x) -> Nx.P (Nx.copy x)) tensors)
  in
  equal ~msg:"reports" (list string) (visits index) (visits copy);
  equal ~msg:"tensors"
    (list (array float_exact))
    (leaves_of index) (leaves_of copy);
  equal ~msg:"positions" (array int)
    (ints (Cache_index.positions index))
    (ints (Cache_index.positions copy))

(* Sequence state: read and write *)

let seq_lanes = 3
and seq_entry = 2
and seq_length = 80

let seq_room =
  Cache_index.room Nx.Host.on (Lanes { batch = seq_lanes; length = seq_length })

(* A lane of a call sits out as padding, starts its sequence at position 0, goes
   on from where it stopped, or rewinds to a position after 0 and before where
   it stopped, with [n] tokens. *)
type plan = Sit | Start of int | Go_on of int | Rewind of int * int
type seq_call = { plans : plan array; salt : int }

let pp_plan ppf = function
  | Sit -> Format.pp_print_string ppf "sit"
  | Start n -> Format.fprintf ppf "start %d" n
  | Go_on n -> Format.fprintf ppf "go on %d" n
  | Rewind (k, n) -> Format.fprintf ppf "rewind %d by %d" n k

let seq_call_gen =
  let open Gen in
  let n = int_range 1 3 in
  let plan =
    frequency
      [
        (1, constant Sit);
        (2, map (fun n -> Start n) n);
        (4, map (fun n -> Go_on n) n);
        (2, map (fun (k, n) -> Rewind (k, n)) (pair (int_range 0 9) n));
      ]
  in
  with_pp
    (fun ppf c ->
      Format.fprintf ppf "[%s] salt %d"
        (String.concat "; "
           (Array.to_list (Array.map (Format.asprintf "%a" pp_plan) c.plans)))
        c.salt)
    (let+ plans = array ~size:(constant seq_lanes) plan
     and+ salt = int_range 0 10 in
     { plans; salt })

(* The run a plan feeds, [(start, n)], from a lane stopped at [next]. *)
let resolve_plan next = function
  | Sit -> (0, 0)
  | Start n -> (0, n)
  | Go_on n -> (next, n)
  | Rewind (k, n) -> if next >= 2 then (1 + (k mod (next - 1)), n) else (next, n)

let seq_value ~salt b p e =
  float_of_int ((((7 * b) + (3 * p) + (5 * e) + salt) mod 11) - 5)

(* What a slot holds before any call, so that a read of it shows. *)
let garbage k = float_of_int (1000 + k)

(* The reference: each lane's state and where it stopped. A call's layer reads
   the state and writes it plus the sum of the lane's tokens' values. *)
type seq_model = { held : float array array; next : int array }

let model_seq () =
  {
    held =
      Array.init seq_lanes (fun b ->
          Array.init seq_entry (fun e -> garbage ((b * seq_entry) + e)));
    next = Array.make seq_lanes 0;
  }

(* [read] is each lane's state, zero for padding and a lane at position 0, its
   later state for a lane that rewinds; [write] stores the next state of each
   lane with a token, a lane of padding keeping its slot. *)
let model_seq_call call m =
  let runs = Array.mapi (fun b p -> resolve_plan m.next.(b) p) call.plans in
  let seq = seq_of_runs runs in
  let some f = Array.exists f (Array.mapi (fun b r -> (m.next.(b), r)) runs) in
  cover "a lane restarts at 0 after a state"
    (some (fun (next, (s, n)) -> n > 0 && s = 0 && next > 0));
  cover "a lane goes on from its state"
    (some (fun (next, (s, n)) -> n > 0 && s > 0 && s = next));
  cover "a lane rewinds and reads its later state"
    (some (fun (next, (s, n)) -> n > 0 && s > 0 && s < next));
  cover "a lane of padding beside a fed lane"
    (some (fun (_, (_, n)) -> n = 0) && some (fun (_, (_, n)) -> n > 0));
  cover "padding before a lane's tokens"
    (some (fun (_, (_, n)) -> n > 0 && n < seq));
  let read = Array.make (seq_lanes * seq_entry) 0. in
  Array.iteri
    (fun b (start, n) ->
      if n > 0 then begin
        let r = if start > 0 then m.held.(b) else Array.make seq_entry 0. in
        Array.blit r 0 read (b * seq_entry) seq_entry;
        m.held.(b) <-
          Array.init seq_entry (fun e ->
              let sum = ref r.(e) in
              for i = 0 to n - 1 do
                sum := !sum +. seq_value ~salt:call.salt b (start + i) e
              done;
              !sum);
        m.next.(b) <- start + n
      end)
    runs;
  (read, Array.concat (Array.to_list m.held))

(* The layer: reads the state, adds the sum of the lane's tokens' values and
   writes it. *)
let seq_layer pos values entries =
  let index = Cache_index.lanes seq_room pos in
  let p = pool_of Cache_index.Sequence entries in
  let r = Cache_index.read index p in
  let real = Nx.greater_equal_s pos 0L in
  let real = Nx.reshape [| Nx.dim 0 pos; Nx.dim 1 pos; 1 |] real in
  let fed = Nx.sum ~axes:[ 1 ] (Nx.where real values (Nx.zeros_like values)) in
  let p = Cache_index.write index p (Nx.add r fed) in
  (r, p.entries)

let seq_layer_compiled =
  fixture (fun () ->
      Compiled.here ();
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
        seq_layer)

type seq_system = { mutable state : Nx.host Nx.float64_t; stopped : int array }

let system_seq () =
  let p =
    Cache_index.pool seq_room Nx.float64 Cache_index.Sequence [| seq_entry |]
  in
  let n = Nx.numel p.entries in
  {
    state = Nx.create Nx.float64 (Nx.shape p.entries) (Array.init n garbage);
    stopped = Array.make seq_lanes 0;
  }

(* The call's positions and values, padding as any negative number and its
   values as noise. *)
let system_seq_call ~compiled call s =
  let runs = Array.mapi (fun b p -> resolve_plan s.stopped.(b) p) call.plans in
  let seq = seq_of_runs runs in
  let pos =
    int64s [| seq_lanes; seq |]
      (Array.init (seq_lanes * seq) (fun k ->
           run_pos ~seq runs (k / seq) (k mod seq)))
  in
  let values =
    Nx.create Nx.float64
      [| seq_lanes; seq; seq_entry |]
      (Array.init
         (seq_lanes * seq * seq_entry)
         (fun k ->
           let e = k mod seq_entry and t = k / seq_entry in
           let b = t / seq and i = t mod seq in
           let p = run_pos ~seq runs b i in
           if p < 0 then 99. else seq_value ~salt:call.salt b p e))
  in
  let layer = if compiled then seq_layer_compiled () else seq_layer in
  let r, state = layer pos values s.state in
  s.state <- state;
  Array.iteri
    (fun b (start, n) -> if n > 0 then s.stopped.(b) <- start + n)
    runs;
  (flat r, flat state)

let seq_test ~compiled =
  let s = abstract "s" in
  let call =
    command "call"
      (seq_call_gen @-> s
      ^-> returns (pair (array float_exact) (array float_exact)))
      model_seq_call
      (system_seq_call ~compiled)
  in
  stateful ~steps:24
    ((if compiled then "compiled: " else "")
    ^ "under lanes, read gives each lane's state at slot b before the call, \
       write stores it after")
    [
      command "state" (Gen.unit @-> makes s) model_seq system_seq;
      call;
      call;
      call;
    ]

let test_sequence_whole () =
  let u = Nx.ones Nx.float64 [| 2; 2; 3 |] in
  let indices =
    [
      ("whole", Cache_index.whole (Nx.zeros Nx.float64 [| 2; 3 |]));
      ("packed", Cache_index.packed (int64s [| 2; 3 |] [| 0; 1; 0; 0; 1; 2 |]));
    ]
  in
  let pool room =
    Cache_index.pool room Nx.float64 Cache_index.Sequence [| 2; 3 |]
  in
  List.iter
    (fun (what, (index, room)) ->
      let p = pool room in
      let r = Cache_index.read index p in
      equal ~msg:(what ^ ": read's shape") (array int) [| 2; 2; 3 |]
        (Nx.shape r);
      equal ~msg:(what ^ ": read") (array float_exact) (Array.make 12 0.)
        (flat r);
      equal ~msg:(what ^ ": write is p") bool true
        (Cache_index.write index p u == p))
    indices;
  Compiled.here ();
  let step index entries u =
    let p = pool_of Cache_index.Sequence entries in
    (Cache_index.read index p, (Cache_index.write index p u).entries)
  in
  List.iter
    (fun (what, (index, room)) ->
      let r, entries =
        Rune.jit
          Nx.Ptree.(
            index_s @-> tensor @-> tensor @-> returns (pair tensor tensor))
          step index (pool room).entries u
      in
      equal ~msg:(what ^ ": compiled read") (array float_exact)
        (Array.make 12 0.) (flat r);
      equal
        ~msg:(what ^ ": compiled write's shape")
        (array int) [| 0; 2; 3 |] (Nx.shape entries))
    indices

let sequence_refusals =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 4 }) in
  let p = Cache_index.pool room Nx.float64 Cache_index.Sequence [| 3 |] in
  let pos = int64s [| 2; 1 |] [| 0; 1 |] in
  let lanes = Cache_index.lanes room pos in
  let u = Nx.zeros Nx.float64 [| 2; 3 |] in
  let without =
    fst
      (Cache_index.make ~pos
         [ (store_of 4, int64s [| 2; 4 |] (Array.init 8 Fun.id), pos) ])
  in
  let read index () = ignore (Cache_index.read index p) in
  let write ?(u = u) index () = ignore (Cache_index.write index p u) in
  let whole = fst (Cache_index.whole u) in
  [
    ("read", "an index of make without the Sequence store", read without);
    ("write", "an index of make without the Sequence store", write without);
    ( "read",
      "a pool without a slot axis",
      fun () ->
        ignore
          (Cache_index.read lanes
             (pool_of Cache_index.Sequence (Nx.zeros Nx.float64 [||]))) );
    ( "write",
      "u of another entry",
      write ~u:(Nx.zeros Nx.float64 [| 2; 4 |]) lanes );
    ( "write",
      "u of another batch",
      write ~u:(Nx.zeros Nx.float64 [| 3; 3 |]) lanes );
    ( "write",
      "u of another shape on a whole index",
      write ~u:(Nx.zeros Nx.float64 [| 2; 4 |]) whole );
  ]

(* Steps of their own positions, states and values, stacked along a new axis 0
   under Rune.vmap, are each step alone: the index made inside the mapped
   function. *)
let law_sequence_vmap steps =
  let n = List.length steps in
  cover "one step" (n = 1);
  cover "three steps" (n = 3);
  let seq = 2 in
  let inputs =
    List.map
      (fun (runs, salt) ->
        let pos =
          int64s [| seq_lanes; seq |]
            (Array.init (seq_lanes * seq) (fun k ->
                 run_pos ~seq runs (k / seq) (k mod seq)))
        in
        let values =
          Nx.create Nx.float64
            [| seq_lanes; seq; seq_entry |]
            (Array.init
               (seq_lanes * seq * seq_entry)
               (fun k -> float_of_int (((k * 7) + salt) mod 13)))
        in
        let state =
          Nx.create Nx.float64 [| seq_lanes; seq_entry |]
            (Array.init (seq_lanes * seq_entry) (fun k -> garbage (k + salt)))
        in
        (pos, values, state))
      steps
  in
  let stack f =
    Nx.concatenate ~axis:0
      (List.map
         (fun x ->
           let t = f x in
           Nx.reshape (Array.append [| 1 |] (Nx.shape t)) t)
         inputs)
  in
  let r, state =
    Rune.vmap
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
      seq_layer
      (stack (fun (p, _, _) -> p))
      (stack (fun (_, v, _) -> v))
      (stack (fun (_, _, s) -> s))
  in
  List.iteri
    (fun i (pos, values, s) ->
      let r', s' = seq_layer pos values s in
      let msg what = Printf.sprintf "step %d, %s" i what in
      equal ~msg:(msg "read") (array float_exact) (flat r')
        (flat (Nx.slice [ I i ] r));
      equal ~msg:(msg "state") (array float_exact) (flat s')
        (flat (Nx.slice [ I i ] state)))
    inputs

let vmap_steps_gen =
  let open Gen in
  let run =
    let* n = int_range 0 2 in
    let+ start = int_range 0 5 in
    (start, n)
  in
  let step = pair (array ~size:(constant seq_lanes) run) (int_range 0 12) in
  with_pp
    (fun ppf steps ->
      Format.pp_print_string ppf
        (String.concat " / "
           (List.map
              (fun (runs, salt) ->
                Printf.sprintf "%s salt %d" (runs_s runs) salt)
              steps)))
    (list ~size:(int_range 1 3) step)

(* read and write are piecewise linear: the gradient of a weighted sum of read's
   result and write's pool is its weights where each reads its argument, and
   central differences of step 1 give it exactly. *)
let law_sequence_grad (runs, salt) =
  let seq = seq_of_runs runs in
  cover "a lane at position 0"
    (Array.exists (fun (s, n) -> n > 0 && s = 0) runs);
  cover "a lane after position 0"
    (Array.exists (fun (s, n) -> n > 0 && s > 0) runs);
  cover "a lane of padding" (Array.exists (fun (_, n) -> n = 0) runs);
  let pos =
    int64s [| seq_lanes; seq |]
      (Array.init (seq_lanes * seq) (fun k ->
           run_pos ~seq runs (k / seq) (k mod seq)))
  in
  let shape = [| seq_lanes; seq_entry |] in
  let weights k =
    Nx.create Nx.float64 shape
      (Array.init (seq_lanes * seq_entry) (fun i ->
           float_of_int (((((i + k) * 5) + salt) mod 7) - 3)))
  in
  let c1 = weights 1 and c2 = weights 2 in
  let f (x, u) =
    let index = Cache_index.lanes seq_room pos in
    let p = pool_of Cache_index.Sequence x in
    let r = Cache_index.read index p in
    let p' = Cache_index.write index p u in
    Nx.add (Nx.sum (Nx.mul c1 r)) (Nx.sum (Nx.mul c2 p'.entries))
  in
  let x = weights 3 and u = weights 4 in
  let gx, gu = Rune.grad Nx.Ptree.(pair tensor tensor) f (x, u) in
  let n = seq_lanes * seq_entry in
  let unit k =
    Nx.create Nx.float64 shape
      (Array.init n (fun i -> if i = k then 1. else 0.))
  in
  let central g =
    Array.init n (fun k ->
        let e = unit k in
        let at d = Nx.item [] (g (Nx.mul_s e d)) in
        (at 1. -. at (-1.)) /. 2.)
  in
  equal ~msg:"d/dstate" (array float_exact)
    (central (fun d -> f (Nx.add x d, u)))
    (flat gx);
  equal ~msg:"d/du" (array float_exact)
    (central (fun d -> f (x, Nx.add u d)))
    (flat gu)

let grad_runs_gen =
  let open Gen in
  let run =
    let* n = int_range 0 2 in
    let+ start = int_range 0 4 in
    (start, n)
  in
  with_pp
    (fun ppf (runs, salt) -> Format.fprintf ppf "%s salt %d" (runs_s runs) salt)
    (pair (array ~size:(constant seq_lanes) run) (int_range 0 6))

(* recent *)

type ('a, 'b) kind = {
  kind : string;
  dtype : ('a, 'b) Nx.dtype;
  of_code : int -> 'a;
  zero : 'a;
  noise : 'a;
  witness : 'a testable;
}

type any_kind = Kind : ('a, 'b) kind -> any_kind

let codes = 200

(* Integers of at most 8 significant bits: bfloat16 holds each. *)
let float_kind kind dtype =
  let of_code = function
    | 0 -> -0.
    | 1 -> Float.infinity
    | 2 -> Float.neg_infinity
    | c -> float_of_int (c - 100)
  in
  { kind; dtype; of_code; zero = 0.; noise = Float.nan; witness = float_exact }

let int64_kind =
  let of_code = function
    | 0 -> Int64.max_int
    | 1 -> Int64.min_int
    | c -> Int64.of_int (c - 100)
  in
  {
    kind = "int64";
    dtype = Nx.int64;
    of_code;
    zero = 0L;
    noise = 7777L;
    witness = int64;
  }

let bool_kind =
  {
    kind = "bool";
    dtype = Nx.bool;
    of_code = (fun c -> c land 1 = 1);
    zero = false;
    noise = true;
    witness = bool;
  }

let kinds =
  [
    Kind (float_kind "float32" Nx.float32);
    Kind (float_kind "bfloat16" Nx.bfloat16);
    Kind int64_kind;
    Kind bool_kind;
  ]

let ring_lanes = 3
and ring_length = 256

let ring_room =
  Cache_index.room Nx.Host.on
    (Lanes { batch = ring_lanes; length = ring_length })

(* A tail of [r] values of shape [rest] a lane. *)
type ring_shape = { r : int; rest : int array }

let elements shape = Array.fold_left ( * ) 1 shape.rest

(* A lane sits out, goes on [back] positions before where it stopped, or
   restarts at position 0, feeding [n] tokens. *)
type action = Sit | Feed of { back : int; n : int } | Restart of int

(* A call: each lane's action, the columns of padding before the longest lane,
   and what its values are drawn from. *)
type call = { actions : action array; slack : int; salt : int }

let pp_call ppf c =
  let action = function
    | Sit -> "sit"
    | Feed { back = 0; n } -> Printf.sprintf "feed %d" n
    | Feed { back; n } -> Printf.sprintf "back %d, feed %d" back n
    | Restart n -> Printf.sprintf "restart, feed %d" n
  in
  Format.fprintf ppf "%s; slack %d; salt %d"
    (String.concat " | " (Array.to_list (Array.map action c.actions)))
    c.slack c.salt

let call_gen =
  let open Gen in
  let n = frequency [ (2, constant 1); (3, int_range 2 9) ] in
  let action =
    frequency
      [
        (2, constant Sit);
        (4, map (fun n -> Feed { back = 0; n }) n);
        (3, map (fun (back, n) -> Feed { back; n }) (pair (int_range 1 3) n));
        (2, map (fun n -> Restart n) n);
      ]
  in
  with_pp pp_call
    (let+ actions = array ~size:(constant ring_lanes) action
     and+ slack = int_range 0 1
     and+ salt = int_range 0 (codes - 1) in
     { actions; slack; salt })

(* Where a lane's tokens start and how many they are, from [next]. *)
let planned next = function
  | Sit -> (next, 0)
  | Restart n -> (0, n)
  | Feed { back; n } -> (next - min back next, n)

let ring_seq call plans =
  call.slack + Array.fold_left (fun s (_, n) -> max s n) 1 plans

(* The value of lane [b] at position [p], its elements in C order. *)
let value k shape ~salt b p =
  Array.init (elements shape) (fun e ->
      k.of_code ((salt + (31 * b) + (7 * p) + e) mod codes))

(* The model: each lane's next position and its tail of [r] values. *)
type 'a ringed = {
  shape : ring_shape;
  next : int array;
  tails : 'a array array array;
}

(* The system: the tail pool's entries, and where the lanes stand, to lay the
   next call. *)
type ('a, 'b) fed = {
  laid : ring_shape;
  stood : int array;
  mutable fed : ('a, 'b, Nx.host) Nx.t;
}

let rests = [| [||]; [| 1 |]; [| 2; 3 |] |]

let ring_gen =
  Gen.(
    triple (int_range 1 3)
      (int_range 0 (Array.length rests - 1))
      (int_range 0 (codes - 1)))

let ring_shape (r, rest, _) = { r; rest = rests.(rest) }

(* Tails of values no call stored, so that a read of one before its lane's first
   store would show. *)
let model_ring k ((_, _, salt) as drawn) =
  let shape = ring_shape drawn in
  {
    shape;
    next = Array.make ring_lanes 0;
    tails =
      Array.init ring_lanes (fun b ->
          Array.init shape.r (fun s -> value k shape ~salt b (1000 + s)));
  }

let system_ring k drawn =
  let m = model_ring k drawn in
  let flat =
    Array.concat (List.concat_map Array.to_list (Array.to_list m.tails))
  in
  let shape = Array.append [| ring_lanes; m.shape.r |] m.shape.rest in
  {
    laid = m.shape;
    stood = Array.make ring_lanes 0;
    fed = Nx.create k.dtype shape flat;
  }

(* What the .mli says of a call: [seen] is each lane's tokens in its last
   columns and its history in the [r] before them, zero elsewhere, the history
   its tail unless the lane starts at 0; a lane that steps back reads its later
   tail. [tail'] is each fed lane's last [r] values. *)
let model_recent k call m =
  let { r; _ } = m.shape and w = elements m.shape in
  let plans = Array.mapi (fun b a -> planned m.next.(b) a) call.actions in
  let seq = ring_seq call plans in
  let fed = Array.exists (fun (_, n) -> n > 0) plans in
  let some f = Array.exists f (Array.mapi (fun b p -> (m.next.(b), p)) plans) in
  cover "a lane sits out beside a fed lane"
    (fed && Array.exists (fun (_, n) -> n = 0) plans);
  cover "a call of fewer tokens than the tail holds"
    (some (fun (_, (_, n)) -> n > 0 && n < r));
  cover "a call of more tokens than the tail holds"
    (some (fun (_, (_, n)) -> n > r));
  cover "a restart at position 0"
    (some (fun (next, (start, n)) -> n > 0 && start = 0 && next > 0));
  cover "a lane goes on from where it stopped"
    (some (fun (next, (start, n)) -> n > 0 && start > 0 && start = next));
  cover "a lane steps back and reads its later tail"
    (some (fun (next, (start, n)) -> n > 0 && start > 0 && start < next));
  cover "padding before a fed lane's tokens"
    (some (fun (_, (_, n)) -> n > 0 && n < seq));
  let seen = Array.make (ring_lanes * (r + seq) * w) k.zero in
  Array.iteri
    (fun b (start, n) ->
      if n > 0 then begin
        let history =
          if start > 0 then m.tails.(b) else Array.make r (Array.make w k.zero)
        in
        let tokens =
          Array.init n (fun i -> value k m.shape ~salt:call.salt b (start + i))
        in
        let held = Array.append history tokens in
        Array.iteri
          (fun c v ->
            Array.blit v 0 seen (((b * (r + seq)) + seq - n + c) * w) w)
          held;
        m.tails.(b) <- Array.sub held n r;
        m.next.(b) <- start + n
      end)
    plans;
  (seen, Array.concat (List.concat_map Array.to_list (Array.to_list m.tails)))

(* The call's positions, padding as any negative number, and its values, padding
   as noise. *)
let system_recent k call s =
  let w = elements s.laid in
  let plans = Array.mapi (fun b a -> planned s.stood.(b) a) call.actions in
  let seq = ring_seq call plans in
  let pos =
    Array.init (ring_lanes * seq) (fun t ->
        [| -1; -2; min_int |].((call.salt + t) mod 3))
  in
  let values = Array.make (ring_lanes * seq * w) k.noise in
  Array.iteri
    (fun b (start, n) ->
      for i = 0 to n - 1 do
        let t = (b * seq) + seq - n + i in
        pos.(t) <- start + i;
        Array.blit
          (value k s.laid ~salt:call.salt b (start + i))
          0 values (t * w) w
      done)
    plans;
  let index = Cache_index.lanes ring_room (int64s [| ring_lanes; seq |] pos) in
  let values =
    Nx.create k.dtype (Array.append [| ring_lanes; seq |] s.laid.rest) values
  in
  let seen, tail =
    Cache_index.recent index (pool_of Cache_index.Sequence s.fed) values
  in
  s.fed <- tail.entries;
  Array.iteri (fun b (start, n) -> if n > 0 then s.stood.(b) <- start + n) plans;
  (Nx.to_array seen, Nx.to_array tail.entries)

let ring_test (Kind k) =
  let state = abstract "s" in
  let recent =
    command "recent"
      (call_gen @-> state ^-> returns (pair (array k.witness) (array k.witness)))
      (model_recent k) (system_recent k)
  in
  stateful ~steps:24
    (k.kind
   ^ ": seen is each lane's history then its tokens, the tail its last values")
    [
      command "tail" (ring_gen @-> makes state) (model_ring k) (system_ring k);
      recent;
      recent;
      recent;
    ]

(* Sequences fed through [recent] in calls of any lengths, then a convolution
   without padding, against the causal convolution of each whole sequence.
   Values and weights are small integers, so every sum is exact whatever its
   order. *)
type fed_conv = { dilation : int; chunks : (int * int) list }

let fed_conv_gen =
  let open Gen in
  let n =
    frequency [ (1, constant 0); (4, int_range 1 5); (1, int_range 6 13) ]
  in
  let pp ppf c =
    Format.fprintf ppf "dilation %d, calls of %s" c.dilation
      (String.concat " "
         (List.map (fun (a, b) -> Printf.sprintf "%d|%d" a b) c.chunks))
  in
  with_pp pp
    (let+ dilation = of_list [ 1; 3 ]
     and+ chunks = list ~size:(int_range 1 6) (pair n n) in
     { dilation; chunks })

let law_conv c =
  let taps = 4 and channels = 3 in
  let reach = c.dilation * (taps - 1) in
  let conv =
    {
      Conv.w =
        Nx.create Nx.float32 [| channels; taps; 1 |]
          (Array.init (channels * taps) (fun i ->
               float_of_int ((5 * i mod 7) - 3)));
      b = None;
    }
  in
  let apply ?padding x =
    Conv.apply ?padding ~dilation:[| c.dilation |] ~groups:channels conv x
  in
  let value b p ch =
    float_of_int ((((17 * b) + (5 * p) + (3 * ch)) mod 11) - 5)
  in
  let lane_ns b =
    List.map (fun (n0, n1) -> if b = 0 then n0 else n1) c.chunks
  in
  let some f = List.exists (fun (n0, n1) -> f n0 || f n1) c.chunks in
  cover "dilation 3, a reach of 9" (c.dilation = 3);
  cover "a lane sits a call out beside a fed lane"
    (List.exists (fun (n0, n1) -> n0 = 0 <> (n1 = 0)) c.chunks);
  cover "a call of fewer tokens than the reach"
    (some (fun n -> n > 0 && n < reach));
  cover "a call of more tokens than the reach" (some (fun n -> n > reach));
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 128 }) in
  (* Positions before 0 read zero and never the tail, which holds NaN. *)
  let tail = ref (Nx.full Nx.float32 [| 2; reach; channels |] Float.nan) in
  let next = [| 0; 0 |] and fed = [| []; [] |] in
  List.iter
    (fun (n0, n1) ->
      let ns = [| n0; n1 |] in
      let seq = max 1 (max n0 n1) in
      let token t = (t mod seq) - (seq - ns.(t / seq)) in
      let pos =
        Array.init (2 * seq) (fun t ->
            if token t < 0 then -1 else next.(t / seq) + token t)
      in
      let values =
        Array.init
          (2 * seq * channels)
          (fun e ->
            let t = e / channels in
            if token t < 0 then Float.nan
            else value (t / seq) pos.(t) (e mod channels))
      in
      let index = Cache_index.lanes room (int64s [| 2; seq |] pos) in
      let seen, tail' =
        Cache_index.recent index
          (pool_of Cache_index.Sequence !tail)
          (floats [| 2; seq; channels |] values)
      in
      tail := tail'.entries;
      let y = flat (apply seen) in
      Array.iteri
        (fun b n ->
          let from = ((b * seq) + seq - n) * channels in
          fed.(b) <- Array.sub y from (n * channels) :: fed.(b);
          next.(b) <- next.(b) + n)
        ns)
    c.chunks;
  List.iter
    (fun b ->
      let n = List.fold_left ( + ) 0 (lane_ns b) in
      let whole =
        if n = 0 then [||]
        else
          flat
            (apply
               ~padding:[| (reach, 0) |]
               (floats [| 1; n; channels |]
                  (Array.init (n * channels) (fun e ->
                       value b (e / channels) (e mod channels)))))
      in
      equal
        ~msg:(Printf.sprintf "lane %d" b)
        (array float_exact) whole
        (Array.concat (List.rev fed.(b))))
    [ 0; 1 ]

(* One sequence of scalars under [r = 2], its Sequence table one cell: slot 0
   holds its committed state, slot 1 is spare. A prompt at positions 0-3,
   holding 1-4, writes slot 0, which its cell names. A chain draft at 4-6,
   holding 5-7, writes the spare, which make names in the cell. Kept whole, the
   next call reads the spare; cut to its first token, the next call reads
   through the prompt's table the committed slot, feeding 5 again ahead of its
   own token. *)
let test_cut_draft () =
  let call ~table ~slot ~from values tail =
    let n = Array.length values in
    let index, tables =
      Cache_index.make
        ~pos:(int64s [| 1; n |] (Array.init n (( + ) from)))
        [
          (sequence, int64s [| 1; 1 |] [| table |], int64s [| 1; 1 |] [| slot |]);
        ]
    in
    let seen, tail =
      Cache_index.recent index
        (pool_of Cache_index.Sequence tail)
        (floats [| 1; n |] values)
    in
    (flat seen, List.map ints tables, tail.entries)
  in
  let cells = list (array int) in
  let tail = Nx.full Nx.float32 [| 2; 2 |] Float.nan in
  let seen, table, tail =
    call ~table:0 ~slot:0 ~from:0 [| 1.; 2.; 3.; 4. |] tail
  in
  equal ~msg:"the prompt sees" (array float_exact)
    [| 0.; 0.; 1.; 2.; 3.; 4. |]
    seen;
  equal ~msg:"the prompt's table" cells [ [| 0 |] ] table;
  let seen, table, tail = call ~table:0 ~slot:1 ~from:4 [| 5.; 6.; 7. |] tail in
  equal ~msg:"the draft sees" (array float_exact) [| 3.; 4.; 5.; 6.; 7. |] seen;
  equal ~msg:"the draft's table names the spare" cells [ [| 1 |] ] table;
  equal ~msg:"the committed slot, then the spare" (array float_exact)
    [| 3.; 4.; 6.; 7. |] (flat tail);
  let seen, _, _ = call ~table:1 ~slot:1 ~from:7 [| 10. |] tail in
  equal ~msg:"kept, the next call reads the spare" (array float_exact)
    [| 6.; 7.; 10. |] seen;
  let seen, table, tail = call ~table:0 ~slot:1 ~from:4 [| 5.; 10. |] tail in
  equal ~msg:"cut, the next call reads the committed slot" (array float_exact)
    [| 3.; 4.; 5.; 10. |] seen;
  equal ~msg:"cut, the spare holds the kept token and the next"
    (array float_exact) [| 3.; 4.; 5.; 10. |] (flat tail);
  equal ~msg:"cut, the call's table names the spare" cells [ [| 1 |] ] table

(* Lane 0 is at position 3 of row 0, whose cell names slot 0; lanes 1 and 2 name
   no row and are padding. *)
let test_recent_lost_lane () =
  let index, _ =
    Cache_index.make
      ~row:(int64s [| 3 |] [| 0; -1; 5 |])
      ~pos:(int64s [| 3; 1 |] [| 3; 3; 3 |])
      [ (sequence, int64s [| 1; 1 |] [| 0 |], int64s [| 3; 1 |] [| 0; 1; 2 |]) ]
  in
  let seen, tail =
    Cache_index.recent index
      (pool_of Cache_index.Sequence (floats [| 3; 1 |] [| 10.; 20.; 30. |]))
      (floats [| 3; 1 |] [| 1.; 2.; 3. |])
  in
  equal ~msg:"seen" (array float_exact)
    [| 10.; 1.; 0.; 0.; 0.; 0. |]
    (flat seen);
  equal ~msg:"tail" (array float_exact) [| 1.; 20.; 30. |] (flat tail.entries)

(* On a whole index every lane starts at 0, and the room holds no slot. *)
let test_recent_whole () =
  let values = floats [| 2; 2; 1 |] [| 1.; 2.; 3.; 4. |] in
  let index, room = Cache_index.whole values in
  let tail = Cache_index.pool room Nx.float32 Cache_index.Sequence [| 2; 1 |] in
  let seen, tail' = Cache_index.recent index tail values in
  equal ~msg:"seen" (array float_exact)
    [| 0.; 0.; 1.; 2.; 0.; 0.; 3.; 4. |]
    (flat seen);
  equal ~msg:"tail" (array int) [| 0; 2; 1 |] (Nx.shape tail'.entries)

let test_recent_no_elements () =
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 4 }) in
  let seen, tail =
    Cache_index.recent
      (Cache_index.lanes room (int64s [| 2; 1 |] [| 0; 1 |]))
      (pool_of Cache_index.Sequence (Nx.zeros Nx.float32 [| 2; 3; 0 |]))
      (Nx.zeros Nx.float32 [| 2; 1; 0 |])
  in
  equal ~msg:"seen" (array int) [| 2; 4; 0 |] (Nx.shape seen);
  equal ~msg:"tail" (array int) [| 2; 3; 0 |] (Nx.shape tail.entries)

let recent_s () =
  Nx.Ptree.(index_s @-> tensor @-> tensor @-> returns (pair tensor tensor))

let recent_step index values tail =
  let seen, tail =
    Cache_index.recent index (pool_of Cache_index.Sequence tail) values
  in
  (seen, tail.entries)

(* Compiled, the index an input, recent gives what it gives eagerly, and calls
   at other positions replay one program. *)
let test_recent_compiled () =
  Compiled.here ();
  let traces = ref 0 in
  let step =
    Rune.jit (recent_s ()) (fun index values tail ->
        incr traces;
        recent_step index values tail)
  in
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 2; length = 16 }) in
  let values =
    floats [| 2; 3; 2 |] (Array.init 12 (fun i -> float_of_int (i + 1)))
  in
  let tail =
    floats [| 2; 2; 2 |] (Array.init 8 (fun i -> float_of_int (50 + i)))
  in
  List.iter
    (fun pos ->
      let index = Cache_index.lanes room (int64s [| 2; 3 |] pos) in
      let seen, tail' = recent_step index values tail in
      let seen_c, tail_c = step index values tail in
      equal ~msg:"seen" (array float_exact) (flat seen) (flat seen_c);
      equal ~msg:"tail" (array float_exact) (flat tail') (flat tail_c))
    [
      [| 0; 1; 2; 4; 5; 6 |]; [| -1; 7; 8; -1; -1; -1 |]; [| 2; 3; 4; 0; 1; 2 |];
    ];
  equal ~msg:"traces" int 1 !traces

let recent_refusals =
  let f32 shape = Nx.zeros Nx.float32 shape in
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 1; length = 8 }) in
  let pos = int64s [| 1; 2 |] [| 0; 1 |] in
  let lanes = Cache_index.lanes room pos in
  let recent ?(values = [| 1; 2; 2 |]) ?(tail = [| 1; 4; 2 |]) index () =
    ignore
      (Cache_index.recent index
         (pool_of Cache_index.Sequence (f32 tail))
         (f32 values))
  in
  let without =
    fst
      (Cache_index.make ~pos
         [ (store_of 8, int64s [| 1; 8 |] (Array.init 8 Fun.id), pos) ])
  in
  [
    ("an index of make without the Sequence store", recent without);
    ("values of another batch", recent ~values:[| 2; 2; 2 |] lanes);
    ("values of another seq", recent ~values:[| 1; 3; 2 |] lanes);
    ("values of another width", recent ~values:[| 1; 2; 3 |] lanes);
    ("values of another rank", recent ~values:[| 1; 2 |] lanes);
    ("a tail of another width", recent ~tail:[| 1; 4; 3 |] lanes);
    ("a tail without an r axis", recent ~values:[| 1; 2 |] ~tail:[| 1 |] lanes);
  ]

(* Lanes [recent] refuses at a wait, compiled as eagerly: their positions are
   not one run after their padding. *)
let misplaced =
  [
    ("a sequence started after other tokens", [| 5; 6; 0; 1 |]);
    ("padding after a token", [| 5; 6; -1 |]);
    ("a position skipped", [| 0; 2 |]);
    ("a position repeated", [| 1; 1 |]);
    ("positions that descend", [| 1; 0 |]);
  ]

let test_misplaced (_, pos) =
  Compiled.here ();
  let seq = Array.length pos in
  let room = Cache_index.room Nx.Host.on (Lanes { batch = 1; length = 8 }) in
  let index = Cache_index.lanes room (int64s [| 1; seq |] pos) in
  let values = Nx.zeros Nx.float32 [| 1; seq |] in
  let tail = Nx.zeros Nx.float32 [| 1; 4 |] in
  let refused recent =
    raises_match (Exn.invalid_arg ~sub:"Cache_index.recent: lane 0") (fun () ->
        recent index values tail)
  in
  refused recent_step;
  refused (Rune.jit (recent_s ()) recent_step)

let () =
  let id = fst and id3 (i, _, _) = i and id4 (i, _, _, _) = i in
  let refused (_, fn, f) = refuses fn ((), f) in
  exit
    (run "kaun cache index"
       [
         group "room"
           [
             cases ~id "raises on a negative size" room_refusals
               (refuses "room");
           ];
         group "pool"
           [
             cases ~id:id4 "has the room's slots for its store, zeros"
               slot_counts test_slot_count;
             cases ~id "raises on a store field, a cut or a count" pool_refusals
               (refuses "pool");
           ];
         group "walk_pool"
           [
             cases ~id:id3 "reports one case naming the store, then entries"
               pool_reports test_pool_reports;
           ];
         group "stores"
           [
             prop
               "are each store in walk order, with its arrays' entry bytes \
                summed"
               described_gen law_stores;
             test "a cut entry takes its largest window on a device"
               test_stores_cut;
             test "are none for a state of no pools" test_stores_none;
             test "raises naming an array in no pool" test_stores_outside;
           ];
         group "lanes"
           [
             prop
               "lane b holds column j at slot b * w + j, padding writes \
                nothing, eagerly and compiled"
               laned_gen law_lanes_cells;
             cases ~id "raises on a room or a shape it cannot hold"
               lanes_refusals (refuses "lanes");
             test "raises at a wait on a position at or past the length"
               test_lanes_length;
             cases ~id:id3 "a pool of other slots than the room's raises"
               room_slot_refusals refused;
           ];
         group "make"
           [
             prop
               "names each written slot and reads through the tables, eagerly \
                and compiled"
               made_gen law_made;
             test "lanes of one row see each other's tokens"
               test_made_shared_row;
             test "without row, lane b reads row b" test_made_default_row;
             prop
               "a tree reads the table before its least position, then its \
                tokens, eagerly and compiled"
               treed_gen law_tree;
             cases ~id:id3 "a tree refuses blocks and the Sequence store"
               tree_refusals (fun (fn, _, f) -> refuses fn ((), f));
             cases ~id "raises on a shape, a store twice or a wide table"
               make_refusals (refuses "make");
             cases ~id:id4 "raises at a wait, eagerly and compiled" make_waits
               test_make_wait;
           ];
         group "whole"
           [
             test "positions count from 0" test_whole_positions;
             cases ~id:id4 "a token reads its lane's tokens, the room no slot"
               whole_reads test_whole_read;
             test "lies beside its argument" test_beside;
             cases ~id "raises on fewer than two axes or an empty one"
               whole_refusals (refuses "whole");
           ];
         group "packed"
           [
             test "a token reads the tokens of its sequence" test_packed;
             cases ~id:id3 "raises on a shape, blocks or recent" packed_refusals
               refused;
           ];
         group "positions"
           [
             cases ~id:id3 "are each token's position, -1 at padding"
               positions_rows test_positions;
           ];
         group "extend"
           [
             cases ~id "raises on values of another shape or a missing store"
               extend_refusals (refuses "extend");
           ];
         group "walk"
           [
             cases ~id "indices a program tells apart report differently"
               differing test_differing;
             cases ~id "indices one program serves report alike" agreeing
               test_agreeing;
             test "make reports each store in the order given" test_made_stores;
             cases ~id "rebuilds an index from its tensors" round_trips
               test_round_trip;
           ];
         group "recent"
           (List.map ring_test kinds
           @ [
               prop
                 "a convolution over seen is the causal convolution of each \
                  whole sequence"
                 fed_conv_gen law_conv;
               test "a cut chain draft reads the committed slot" test_cut_draft;
               test "a lane whose row is outside the table is padding"
                 test_recent_lost_lane;
               test "on a whole index every lane starts at 0" test_recent_whole;
               test "values of no element" test_recent_no_elements;
               test "compiled, the index an input, agrees with eager"
                 test_recent_compiled;
               cases ~id "raises on a shape or a missing store" recent_refusals
                 (refuses "recent");
               cases ~id
                 "raises at a wait on lanes not one run, compiled as eagerly"
                 misplaced test_misplaced;
             ]);
         group "read and write"
           [
             seq_test ~compiled:false;
             seq_test ~compiled:true;
             test "on a whole or packed index, read is zeros and write is p"
               test_sequence_whole;
             prop "Rune.vmap over steps is each step" vmap_steps_gen
               law_sequence_vmap;
             prop "the gradient is the central difference" grad_runs_gen
               law_sequence_grad;
             cases
               ~id:(fun (fn, what, _) -> fn ^ ": " ^ what)
               "raise on an index without the store or a shape"
               sequence_refusals
               (fun (fn, _, f) -> refuses fn ((), f));
           ];
       ])
