(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A range of its own for each loop. *)

open Windtrap
open Tolk

(* The loops that close each identity of a range of [sink] that is no
   thread's. *)
let closed_by sink =
  let is_loop r =
    Ops.op r = Op.Range
    && not (List.mem (Ops.axis_type r) Ops.Axis_type.[ Global; Local; Warp ])
  in
  let loops = Own_ranges.loops sink in
  let identities l =
    List.concat_map Ops.ended_ranges l
    |> List.filter is_loop |> List.map Ops.axis_id |> List.sort_uniq compare
  in
  let all = List.concat_map identities loops in
  List.map
    (fun id -> (id, List.length (List.filter (( = ) id) all)))
    (List.sort_uniq compare all)

let shares_no_range sink = List.for_all (fun (_, n) -> n = 1) (closed_by sink)

let give =
  prop "gives each range that is a loop to one loop" ~count:300 Reductions.drawn
    (fun d ->
      Reductions.cover_shapes d;
      let sink = Reductions.kernel d in
      let own = Own_ranges.give sink in
      let shared = List.filter (fun (_, n) -> n > 1) (closed_by own) in
      equal ~msg:"ranges two loops close" (list (pair (list int) int)) [] shared;
      let is_same = own == sink in
      cover "a kernel whose loops share no range" is_same;
      equal ~msg:"left as it is" bool (shares_no_range sink) is_same)

(* [n] sums over one range of loads of their own, the later within a sum over
   another range if [nested]. *)
let sums ~nested n =
  let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
  and k = Ops.range ~axis_type:Weak (Int 3) [ 1 ] in
  let sum slot =
    let a = Shape.param ~shape:[ Int 12 ] slot Dtype.Float32 in
    if nested && slot > 1 then
      let x = Ops.index a [ Ops.O.((k * Ops.int 4) + r) ] in
      Ops.reduce (Ops.reduce x Op.Add [ r ]) Op.Add [ k ]
    else Ops.reduce (Ops.index a [ r ]) Op.Add [ r ]
  in
  let out = Shape.param ~shape:[ Int 1 ] 0 Dtype.Float32 in
  let total =
    List.fold_left Ops.add (sum 1) (List.init (n - 1) (fun i -> sum (i + 2)))
  in
  Ops.sink [ Ops.store (Ops.index out [ Ops.int 0 ]) total ]

(* An end over a range of type [inner] for each pair [(from, into)] of buffers,
   which stores in one what it loads of the other, with no [After]: at the same
   trip of the range, and at that of another of type [around] that each runs in
   a loop over, if given. *)
let moves ?(load = fun at -> Ops.load at []) ?around inner pairs =
  let r = Ops.range ~axis_type:inner (Int 4) [ 0 ] in
  let around =
    Option.map (fun t -> Ops.range ~axis_type:t (Int 3) [ 1 ]) around
  in
  let row = Option.value around ~default:(Ops.int 0) in
  let at slot =
    let b = Shape.param ~shape:[ Int 12 ] slot Dtype.Float32 in
    Ops.index b [ Ops.O.((row * Ops.int 4) + r) ]
  in
  let move (from, into) =
    let e = Ops.end_ (Ops.store (at into) (load (at from))) [ r ] in
    match around with None -> e | Some k -> Ops.end_ e [ k ]
  in
  Ops.sink (List.map move pairs)

(* The first end loads what the second stores. *)
let read_then_written = [ (1, 0); (2, 1) ]

let loops =
  let sizes sink = List.map List.length (Own_ranges.loops sink) in
  group "loops"
    [
      test "is one for reductions beside each other over one range" (fun () ->
          equal (list int) [ 3 ] (sizes (sums ~nested:false 3)));
      test "is apart for one within another loop" (fun () ->
          equal (list int) [ 1; 2; 2 ] (sizes (sums ~nested:true 3)));
      test "is one over a weak range where a trip loads what it stores"
        (fun () ->
          equal (list int) [ 2 ] (sizes (moves Weak read_then_written)));
      test "is one over a weak range where each loads what the next stores"
        (fun () ->
          equal (list int) [ 3 ] (sizes (moves Weak [ (1, 0); (2, 1); (0, 2) ])));
      test "joins within a weak loop those of a weak range" (fun () ->
          equal (list int) [ 2; 2 ]
            (sizes (moves ~around:Weak Weak read_then_written)));
    ]

(* A value that is an index is a load of it that lowering adds. *)
let unordered ~is_bare =
  let load at = if is_bare then at else Ops.load at [] in
  let moves ?around inner pairs = moves ~load ?around inner pairs in
  let faults name expected sink =
    let found = lazy (Option.is_some (Own_ranges.unordered sink)) in
    test name (fun () -> equal bool expected (Lazy.force found))
  in
  let j = Ops.range (Int 4) [ 0 ] and i = Ops.range (Int 4) [ 1 ] in
  let storage slot = Shape.param ~shape:[ Int 8 ] slot Dtype.Float32 in
  let at slot p = Ops.index (storage slot) [ p ] in
  let read slot p = load (at slot p) in
  let read_after first slot p =
    load (Ops.index (Ops.after (storage slot) [ first ]) [ p ])
  in
  let store slot p v = Ops.store (at slot p) v in
  let set slot p v = Ops.end_ (store slot p v) [ p ] in
  let sum x r = Ops.reduce x Op.Add [ r ] in
  let within = Ops.O.(i + j) in
  let beside_a_copy x =
    Ops.sink [ store 1 (Ops.int 0) x; set 0 j (read 3 j) ]
  in
  group
    (if is_bare then "unordered, of indices" else "unordered, of loads")
    [
      faults "names loops where one loads what another stores" true
        (moves Loop read_then_written);
      faults "names two that swap" true (moves Loop [ (1, 0); (0, 1) ]);
      faults "names loops in a weak one" true
        (moves ~around:Weak Loop read_then_written);
      faults "names ordered loops around weak ones" true
        (moves ~around:Loop Weak read_then_written);
      faults "names two of three" true (moves Loop [ (3, 0); (2, 1); (4, 2) ]);
      faults "names one that loads in a loop within it" true
        (let total = sum (Ops.mul (read 0 i) (read 2 within)) i in
         Ops.sink [ set 1 j total; set 0 j (read 3 j) ]);
      faults "names one that stores in a loop within it" true
        (let filled = Ops.end_ (store 0 i (read 2 within)) [ i ] in
         Ops.sink [ Ops.end_ filled [ j ]; set 1 j (read 0 j) ]);
      faults "takes an index that no trip changes for a load of each" is_bare
        (beside_a_copy (sum (Ops.mul (read 0 (Ops.int 0)) (read 2 j)) j));
      faults "finds none where a loop before the trips loads" false
        (beside_a_copy (sum (Ops.mul (sum (read 0 i) i) (read 2 j)) j));
      faults "finds none where a loop before both loads" false
        (let copied = read_after (set 1 i (read 0 i)) 1 in
         Ops.sink [ set 0 j (copied j); set 2 j (copied j) ]);
      faults "finds none where a loop stores a sum over its range" false
        (let total = sum (read 0 Ops.O.(int 3 - j)) j in
         let stores = [ store 0 j (read 2 j); store 1 j total ] in
         Ops.sink [ Ops.end_ (Ops.group stores) [ j ] ]);
      faults "finds none where one loads after the other's stores" false
        (let first = set 1 j (read 2 j) in
         Ops.sink [ first; set 0 j (read_after first 1 j) ]);
      faults "finds none over a weak range" false (moves Weak read_then_written);
      faults "finds none where the loops load and store apart" false
        (moves Loop [ (1, 0); (3, 2) ]);
      faults "finds none where a loop stores what it loads" false
        (moves Loop [ (0, 0); (1, 1) ]);
    ]

(* A store for each of [ranges], in a loop over it. *)
let stores ranges =
  let out = Shape.param ~shape:[ Int 8 ] 0 Dtype.Int32 in
  let one i r =
    let first = Ops.int (4 * i) in
    let at = Ops.index out [ Ops.add r first ] in
    Ops.end_ (Ops.store at (Ops.int ~dtype:Dtype.Int32 i)) [ r ]
  in
  Ops.sink (List.mapi one ranges)

let check =
  let r = Ops.range (Int 4) [ 0 ] in
  let trip = Ops.cast r Dtype.Int32 in
  let unended = Ops.sink [ trip ] in
  let reduced = Ops.sink [ Ops.reduce trip Op.Add [ r ] ] in
  let threads axis_type = Ops.range ~axis_type (Int 4) [ 0 ] in
  cases "check"
    ~id:(fun (name, _, _) -> name)
    [
      ( "finds nothing where each loop has one end",
        stores [ r; Ops.range (Int 4) [ 1 ] ],
        None );
      ("finds a loop of two ends", stores [ r; r ], Some "the loop 0 has 2 ends");
      ("finds a loop of none", unended, Some "the loop 0 has 0 ends");
      ("finds a reduction that is left", reduced, Some "the loop 0 has 0 ends");
      ( "finds two loops of one identity",
        stores [ r; Ops.range (Int 3) [ 0 ] ],
        Some "two loops have the identity 0, one below 4 and one below 3" );
      ( "finds nothing where two ends close the ranges of threads",
        stores [ threads Global; threads Global ],
        None );
      ( "finds workgroups and threads of one identity",
        stores [ threads Global; threads Local ],
        Some "two loops have the identity 0, one below 4 and one below 4" );
    ]
    (fun (_, sink, fault) ->
      equal (option string) fault (Own_ranges.check sink))

let () =
  exit
    (run "Tolk.Own_ranges"
       [ give; loops; unordered ~is_bare:false; unordered ~is_bare:true; check ])
