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

let () = exit (run "Tolk.Own_ranges" [ give; loops ])
