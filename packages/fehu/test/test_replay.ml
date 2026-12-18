(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Replay = Fehu.Replay

(* Rows are numbered by their write index w along a ring's lineage: lane l's
   row w holds the id 1000 · w + l, float64, and the pair [id; −id], int64.
   The model of a ring is the number of rows written to it. Slot s holds the
   newest row w with w mod capacity = s; a start is valid when its slot
   holds a row w with w + window ≤ written; a window's ids follow from its
   rows' indices. *)

(* Rows of ids *)

type ids = Nx.host Nx.float64_t * Nx.host Nx.int64_t

let desc = Nx.Ptree.(pair tensor tensor)
let id ~w ~lane = Float.of_int ((1000 * w) + lane)

(* The [id; −id] pair of each id, in order. *)
let pairs ids =
  Array.init
    (2 * Array.length ids)
    (fun j ->
      let i = Int64.of_float ids.(j / 2) in
      if j mod 2 = 0 then i else Int64.neg i)

(* Rows [[t; lanes]] and [[t; lanes; 2]], written from index [from]. *)
let rows ~from ~t ~lanes : ids =
  let ids =
    Array.init (t * lanes) (fun i ->
        id ~w:(from + (i / lanes)) ~lane:(i mod lanes))
  in
  ( Nx.create Nx.float64 [| t; lanes |] ids,
    Nx.create Nx.int64 [| t; lanes; 2 |] (pairs ids) )

(* The ring model *)

type model = {
  capacity : int;
  lanes : int;
  written : int;
  mutable added : bool;  (** An add was made from it, for the covers. *)
}

let pp_model ppf m =
  Format.fprintf ppf "capacity %d, lanes %d, written %d" m.capacity m.lanes
    m.written

let held m = min m.written m.capacity

(* The row slot [s] holds: the w in [written − held, written) with
   w mod capacity = s. *)
let row_at m s =
  let rec down w =
    if w < m.written - held m then None
    else if w mod m.capacity = s then Some w
    else down (w - 1)
  in
  down (m.written - 1)

let in_range m start = 0 <= start && start < m.capacity * m.lanes

(* Its window has been written, and does not run from the newest row into
   the oldest. *)
let valid m ~window start =
  in_range m start
  &&
  match row_at m (start / m.lanes) with
  | Some w -> w + window <= m.written
  | None -> false

let starts m = List.init (m.capacity * m.lanes) Fun.id
let valid_starts m ~window = List.filter (valid m ~window) (starts m)

(* Row k of window i is row w + k of its start's lane, w its slot's row. *)
let windows m ~window starts =
  let n = List.length starts in
  let ids = Array.make (window * n) 0. in
  List.iteri
    (fun i start ->
      let w = Option.get (row_at m (start / m.lanes)) in
      for k = 0 to window - 1 do
        ids.((k * n) + i) <- id ~w:(w + k) ~lane:(start mod m.lanes)
      done)
    starts;
  [
    ("0", Witness.v Nx.float64 [| window; n |] ids);
    ("1", Witness.v Nx.int64 [| window; n; 2 |] (pairs ids));
  ]

let empty capacity lanes =
  cover "empty refused a capacity below 1" (capacity < 1);
  cover "capacity 1" (capacity = 1);
  if capacity < 1 then invalid_arg "Fehu.Replay.empty";
  { capacity; lanes; written = 0; added = false }

let add m t =
  let written = m.written + t in
  cover "an add of no rows" (t = 0);
  cover "an add of more rows than the capacity" (t > m.capacity);
  cover "a ring partly written" (0 < written && written < m.capacity);
  cover "the ring wrapped" (written > m.capacity);
  cover "an older ring was added to" m.added;
  m.added <- true;
  { m with written; added = false }

(* Row r of the add goes in slot (written + r) mod capacity, its lanes in
   order. *)
let wrote m t =
  m.added <- true;
  List.init (t * m.lanes) (fun i ->
      let slot = (m.written + (i / m.lanes)) mod m.capacity in
      (slot * m.lanes) + (i mod m.lanes))

let take m (window, starts) =
  let all_valid = window >= 1 && List.for_all (valid m ~window) starts in
  cover "take of no start" (window >= 1 && starts = []);
  cover "take read a ring an add was made from" (all_valid && m.added);
  let repeated =
    List.length (List.sort_uniq compare starts) < List.length starts
  in
  cover "take of repeated starts" (all_valid && repeated);
  cover "a window as long as the capacity"
    (all_valid && starts <> [] && window = m.capacity);
  cover "a written start refused: its window would run from the newest row \
         into the oldest"
    (window >= 1
    && held m = m.capacity
    && List.exists (fun s -> in_range m s && not (valid m ~window s)) starts);
  if not all_valid then invalid_arg "Fehu.Replay.take";
  windows m ~window starts

(* Uniform draws: refused for a window below 1, n below 0 or fewer rows than
   the window; otherwise n valid starts, and every valid start once n is 64
   times their number. *)
let uniform m window n _seed drawn =
  let refused = window < 1 || n < 0 || held m < window in
  let valid = if window < 1 then [] else valid_starts m ~window in
  let all_drawn = (not refused) && n >= 64 * List.length valid in
  cover "uniform refused too few rows"
    (window >= 1 && n >= 0 && held m < window);
  cover "uniform drew every valid start" all_drawn;
  match drawn with
  | Error e when refused && Exn.invalid_arg ~sub:"Fehu.Replay.uniform" e -> ()
  | Error e -> raise e
  | Ok _ when refused -> fail "uniform drew where it must refuse"
  | Ok drawn ->
      equal ~msg:"the number of starts" int n (List.length drawn);
      List.iter (fun s -> mem ~msg:"a drawn start is valid" int s valid) drawn;
      if all_drawn then
        List.iter
          (fun s -> mem ~msg:"a valid start was drawn" int s drawn)
          valid

(* The requests take is called with, for each window up to the capacity:
   every valid start in order, reversed and repeated, no start, the first
   start not valid, and two out of range; then window 0. *)
let requests m =
  let for_window window =
    let ok = valid_starts m ~window in
    let not_valid = List.filter (fun s -> not (valid m ~window s)) (starts m) in
    List.map
      (fun starts -> (window, starts))
      ((if ok = [] then [] else [ ok; List.rev ok @ List.rev ok ])
      @ [ [] ]
      @ (match not_valid with s :: _ -> [ [ s ] ] | [] -> [])
      @ [ [ -1 ]; [ m.capacity * m.lanes ] ])
  in
  List.concat_map for_window (List.init m.capacity (fun i -> i + 1))
  @ [ (0, [ 0 ]) ]

(* The system: a ring, with its lanes and the rows its lineage wrote, to
   number the rows an add writes. *)

type ring = { ring : (ids, Nx.host) Replay.t; lanes : int; written : int }

let empty_ring capacity lanes =
  let like =
    (Nx.zeros Nx.float64 [| lanes |], Nx.zeros Nx.int64 [| lanes; 2 |])
  in
  { ring = Replay.empty desc ~capacity ~like; lanes; written = 0 }

let add_rows r t =
  let rows = rows ~from:r.written ~t ~lanes:r.lanes in
  let ring, starts = Replay.add desc rows r.ring in
  ({ r with ring; written = r.written + t }, starts)

(* Starts, which are [[n]]. *)
let ints a =
  equal ~msg:"starts are [n]" (array int) [| Nx.numel a |] (Nx.shape a);
  Array.to_list (Array.map Int64.to_int (Nx.to_array a))

let int64s l =
  Nx.create Nx.int64 [| List.length l |]
    (Array.of_list (List.map Int64.of_int l))

let add_ring r t = fst (add_rows r t)
let wrote_starts r t = ints (snd (add_rows r t))

let take_windows r (window, starts) =
  Witness.flatten desc (Replay.take desc ~window (int64s starts) r.ring)

let uniform_starts r window n seed =
  ints (Replay.uniform (Nx.Rng.key seed) ~window ~n r.ring)

let same_valid m r =
  for window = 1 to m.capacity + 1 do
    let v = Replay.valid ~window r.ring in
    equal
      ~msg:(Printf.sprintf "valid ~window:%d" window)
      (pair (array int) (array bool))
      ( [| m.capacity * m.lanes |],
        Array.of_list (List.map (valid m ~window) (starts m)) )
      (Nx.shape v, Nx.to_array v)
  done

let ring = abstract "r" ~pp:pp_model ~invariant:same_valid
let request = among (pair int (list int)) ring requests

let draws =
  let n = Gen.of_list ~pp:Format.pp_print_int in
  Gen.frequency [ (1, n [ -1 ]); (5, Gen.int_range 0 8); (2, n [ 2000 ]) ]

let commands =
  [
    command "empty"
      (Gen.int_range (-1) 8 @-> Gen.int_range 1 3 @-> makes ring)
      empty empty_ring;
    command "add" (ring ^-> Gen.int_range 0 17 @-> makes ring) add add_ring;
    command "wrote"
      (ring ^-> Gen.int_range 0 17 @-> returns (list int))
      wrote wrote_starts;
    command "take"
      (ring ^-> request ^-> returns Witness.arrays)
      take take_windows;
    command "uniform"
      (ring ^-> Gen.int_range (-1) 10 @-> draws @-> Gen.int_range 0 1000
      @-> judges (list int))
      uniform uniform_starts;
  ]

(* A ring of capacity 4 and 2 lanes holding 6 rows, rows 2 to 5 in slots 2,
   3, 0 and 1. For window 2 every slot but the newest's is valid. *)
let draws_alike () =
  let r = add_ring (empty_ring 4 2) 6 in
  let drawn = uniform_starts r 2 60_000 0 in
  let count s = List.length (List.filter (( = ) s) drawn) in
  let counts = List.map count [ 0; 1; 4; 5; 6; 7 ] in
  let chi2 =
    List.fold_left
      (fun acc c -> acc +. (((Float.of_int c -. 10_000.) ** 2.) /. 10_000.))
      0. counts
  in
  at_most float_exact ~than:35.9
    ~msg:(String.concat " " (List.map string_of_int counts))
    chi2

(* Empty rings: like holds nonzero ids, which the ring must not copy. Its
   slots are its arrays with an axis, read at like's paths. *)
let empty_holds_zeros (capacity, lanes) =
  let ids, pairs = rows ~from:1 ~t:1 ~lanes in
  let like = (Nx.reshape [| lanes |] ids, Nx.reshape [| lanes; 2 |] pairs) in
  let ring = Replay.empty desc ~capacity ~like in
  let arrays = Witness.flatten (Replay.ptree desc) ring in
  let slots = List.filter (fun (_, Nx.P a) -> Nx.ndim a > 0) arrays in
  let at_like_path (path, a) =
    match String.index_opt path '.' with
    | Some i -> (String.sub path (i + 1) (String.length path - i - 1), a)
    | None -> (path, a)
  in
  let zeros_before capacity (path, Nx.P a) =
    let shape = Array.append [| capacity |] (Nx.shape a) in
    (path, Nx.P (Nx.zeros (Nx.dtype a) shape))
  in
  equal Witness.arrays
    (List.map (zeros_before capacity) (Witness.flatten desc like))
    (List.map at_like_path slots)

let draw_and_take key ring =
  let starts = Replay.uniform key ~window:2 ~n:16 ring in
  (starts, Replay.take desc ~window:2 starts ring)

let compiled_draw_and_take =
  Rune.jit
    Nx.Ptree.(
      Nx.Rng.ptree @-> Replay.ptree desc @-> returns (pair tensor desc))
    draw_and_take

(* A first add of 2 to 7 rows, up to three more of 0 to 7, and a seed. *)
let adds =
  let open Gen in
  pair
    (pair (int_range 2 7) (list ~size:(int_range 0 3) (int_range 0 7)))
    (int_range 0 1000)

let compiled_is_eager ((first, more), seed) =
  let r = List.fold_left add_ring (empty_ring 5 2) (first :: more) in
  cover "the ring wrapped" (r.written > 5);
  let key = Nx.Rng.key seed in
  Compiled.here ();
  equal
    (Witness.tree Nx.Ptree.(pair tensor desc))
    (draw_and_take key r.ring)
    (compiled_draw_and_take key r.ring)

let reports_capacity_and_lanes () =
  let r = empty_ring 3 4 in
  let reported =
    List.filter_map
      (function Nx.Ptree.Report (_, Int n) -> Some n | _ -> None)
      (Nx.Ptree.visits (Replay.ptree desc) r.ring)
  in
  equal (slist int compare) [ 3; 4 ] reported

(* Refusals: each row raises Invalid_argument with every listed word in its
   message: the function's name, or Nx.Ptree.map2's where the doc says add
   fails as it does, and the first refused start. *)

let a_ring_of_3_rows () = add_ring (empty_ring 4 2) 3
let part = Packed.ptree "part"

let refuses =
  cases
    "empty and add refuse arrays that are absent, without an axis, of unequal \
     leading extents or unlike the slots; valid, a window below 1; take, \
     starts of the wrong rank or a start not valid, which it names"
    ~id:(fun (row, _, _) -> row)
    [
      ( "empty: a like with no array",
        [ "Fehu.Replay.empty" ],
        fun () -> ignore (Replay.empty Nx.Ptree.unit ~capacity:2 ~like:()) );
      ( "empty: an array of rank 0",
        [ "Fehu.Replay.empty" ],
        fun () ->
          ignore
            (Replay.empty Nx.Ptree.tensor ~capacity:2
               ~like:(Nx.scalar Nx.float64 0.)) );
      ( "empty: arrays of leading extents 2 and 3",
        [ "Fehu.Replay.empty" ],
        fun () ->
          let like =
            (Nx.zeros Nx.float64 [| 2 |], Nx.zeros Nx.int64 [| 3; 2 |])
          in
          ignore (Replay.empty desc ~capacity:2 ~like) );
      ( "add: rows of leading extents 2 and 3",
        [ "Fehu.Replay.add" ],
        fun () ->
          let rows =
            ( Nx.zeros Nx.float64 [| 2; 2 |],
              Nx.zeros Nx.int64 [| 3; 2; 2 |] )
          in
          ignore (Replay.add desc rows (a_ring_of_3_rows ()).ring) );
      ( "add: rows of rank 0",
        [ "Fehu.Replay.add" ],
        fun () ->
          let rows = (Nx.scalar Nx.float64 0., Nx.scalar Nx.int64 0L) in
          ignore (Replay.add desc rows (a_ring_of_3_rows ()).ring) );
      ( "add: rows whose trailing shape is not the slots'",
        [ "Fehu.Replay.add" ],
        fun () ->
          let rows =
            ( Nx.zeros Nx.float64 [| 1; 2 |],
              Nx.zeros Nx.int64 [| 1; 2; 3 |] )
          in
          ignore (Replay.add desc rows (a_ring_of_3_rows ()).ring) );
      ( "add: rows of 3 lanes into a ring of 2",
        [ "Fehu.Replay.add" ],
        fun () ->
          ignore (add_ring { (a_ring_of_3_rows ()) with lanes = 3 } 1) );
      ( "add: int64 rows into a float32 ring, as Nx.Ptree.map2 does",
        [ "Nx.Ptree.map2" ],
        fun () ->
          let like = Nx.P (Nx.zeros Nx.float32 [| 2 |]) in
          let rows = Nx.P (Nx.zeros Nx.int64 [| 1; 2 |]) in
          let ring = Replay.empty part ~capacity:2 ~like in
          ignore (Replay.add part rows ring) );
      ( "valid: window 0",
        [ "Fehu.Replay.valid" ],
        fun () -> ignore (Replay.valid ~window:0 (a_ring_of_3_rows ()).ring) );
      ( "take: starts with two axes",
        [ "Fehu.Replay.take"; "starts" ],
        fun () ->
          let starts = Nx.zeros Nx.int64 [| 2; 1 |] in
          ignore (Replay.take desc ~window:2 starts (a_ring_of_3_rows ()).ring)
      );
      ( "take: starts 0, 5 and 7 for window 2, 5 in the newest row's slot and \
         7 in an empty one, naming 5",
        [ "Fehu.Replay.take"; "start 5" ],
        fun () ->
          ignore (take_windows (a_ring_of_3_rows ()) (2, [ 0; 5; 7 ])) );
    ]
    (fun (_, subs, f) ->
      raises_match
        (fun e -> List.for_all (fun sub -> Exn.invalid_arg ~sub e) subs)
        f)

(* Four writes to three slots leave [6; 7] in slot zero, after [4; 5]. *)
let split_starts () =
  let other = Result.get_ok (Rig.software "replay") in
  let module S = (val Nx.devices [ Rig.host; other ]) in
  let t = Nx.Ptree.tensor in
  let like = Nx.zeros_at S.on Nx.int64 [| 2 |] in
  let ring = Replay.empty t ~capacity:3 ~like in
  let rows = Nx.arange_at S.on Nx.int64 0 8 1 |> Nx.reshape [| 4; 2 |] in
  let ring, _ = Replay.add t rows ring in
  let starts = Nx.place (S.split ~axis:0) (int64s [ 5; 4 ]) in
  let windows = Replay.take t ~window:2 starts ring in
  let placement = Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal in
  equal ~msg:"split by window" placement (S.split ~axis:1)
    (Nx.placement windows);
  equal (array int) [| 2; 2 |] (Nx.shape windows);
  equal (array int64) [| 5L; 4L; 7L; 6L |] (Nx.to_array windows)

let a_ring =
  group "a ring"
    [
      stateful ~count:200 ~steps:20
        "holds the last capacity rows of its lanes, and draws and takes \
         windows at valid starts only"
        commands;
      prop ~count:24
        "empty holds zeros, each array shaped [capacity] then like's shape"
        Gen.(pair (int_range 1 8) (int_range 1 3))
        empty_holds_zeros;
      test "uniform draws each valid start alike" draws_alike;
      test "takes whole windows at starts split over devices" split_starts;
      prop ~count:20 "compiled, its draws and windows are its eager ones" adds
        compiled_is_eager;
      test "its walk reports its capacity and lanes" reports_capacity_and_lanes;
      refuses;
    ]

let () = exit (run "Fehu.Replay" [ a_ring ])
