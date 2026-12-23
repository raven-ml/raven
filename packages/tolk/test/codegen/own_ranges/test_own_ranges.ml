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

let loops =
  let sizes sink = List.map List.length (Own_ranges.loops sink) in
  group "loops"
    [
      test "is one for reductions beside each other over one range" (fun () ->
          equal (list int) [ 3 ] (sizes (sums ~nested:false 3)));
      test "is apart for one within another loop" (fun () ->
          equal (list int) [ 1; 2; 2 ] (sizes (sums ~nested:true 3)));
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
    ]
    (fun (_, sink, fault) ->
      equal (option string) fault (Own_ranges.check sink))

let () = exit (run "Tolk.Own_ranges" [ give; loops; check ])
