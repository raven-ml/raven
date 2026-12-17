(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Layout = Nx_array.Layout
module Move = Nx_array.Move

type axis = { first : int; count : int; step : int; back : bool }

let axis (r : Move.range) =
  if r.count <= 1 then
    { first = r.start; count = r.count; step = 1; back = false }
  else
    let step = abs r.step and back = r.step < 0 in
    let first = if back then r.start + ((r.count - 1) * r.step) else r.start in
    { first; count = r.count; step; back }

let axes (rs : Move.range iarray) = Array.map axis (Iarray.to_array rs)
let extent a = ((a.count - 1) * a.step) + 1

let rec gcd a b = if b = 0 then abs a else gcd b (a mod b)

(* [bezout a b] is [(g, p, q)] with [g] the greatest common divisor of [a] and
   [b] and [p a + q b = g]. *)
let rec bezout a b =
  if b = 0 then (a, 1, 0)
  else
    let g, p, q = bezout b (a mod b) in
    (g, q, p - (a / b * q))

(* The indices the regions [x] and [y] along one axis share, ascending. One
   index has no step: it is in the other region or not. Two steps [s] and [t]
   share the indices congruent to one [r] modulo their least common multiple,
   where [y]'s first less [x]'s is a multiple of their greatest common divisor
   (the Chinese remainder theorem), from the least of them past the later first
   to the earlier last. *)
let shared x y =
  let lo = max x.first y.first in
  let hi = min (x.first + extent x - 1) (y.first + extent y - 1) in
  let holds a i = (i - a.first) mod a.step = 0 in
  let one i = Some { first = i; count = 1; step = 1; back = false } in
  if x.count = 0 || y.count = 0 || lo > hi then None
  else if x.count = 1 then if holds y x.first then one x.first else None
  else if y.count = 1 then if holds x y.first then one y.first else None
  else
    let s = x.step and t = y.step in
    let g, p, _ = bezout s t in
    let d = y.first - x.first in
    if d mod g <> 0 then None
    else
      let l = s / g * t in
      let r = x.first + (s * (d / g * p mod (t / g))) in
      let first = lo + ((((r - lo) mod l) + l) mod l) in
      if first > hi then None
      else
        let count = ((hi - first) / l) + 1 in
        Some { first; count; step = (if count = 1 then 1 else l); back = false }

let meet b c = Array.for_all2 (fun x y -> Option.is_some (shared x y)) b c

(* Sources *)

type source = {
  region : Move.range iarray;
  flipped : int list;
  summed : int list;
  order : int list;
}

(* Whether the windows [w] along an axis read each element once, [n] of them: no
   two taps' elements meet. *)
let once (w : Move.window) n =
  let tap j =
    axis ({ start = j * w.dilation; count = n; step = w.step } : Move.range)
  in
  let rec apart j =
    j >= w.size
    || List.for_all
         (fun i -> Option.is_none (shared (tap i) (tap j)))
         (List.init j Fun.id)
       && apart (j + 1)
  in
  n = 0 || apart 1

(* The operand is laid out in C order, so a position of the part's layout over
   it is an element's index in that order, and the part's strides are its steps
   there. Its normal form starts at its lowest position, which flips each
   negative step, sorts the steps, and joins each to the next where that one is
   its whole run, as row [0] of a [[4; 6]] array reshaped [[2; 3; 4]] joins a
   step of 1 by 4 and one of 4 by 3 into one run of 12. A run of [c] steps [g]
   moves along the one axis [k] with [g = t (st k)] and [t < s.(k)]. Where its
   steps span the axis or more, as [(c - 1) t >= s.(k)], it is runs of [w] steps
   along [k], where [w t = s.(k)], a step [st (k - 1)] apart along the next axis
   out, which splits in turn: the run of 12 is two of 6, [x[0:2]]. The part
   reads each element of one region once exactly where each axis of the operand
   then holds at most one range, within the axis: two ranges along one axis
   never chain, as two runs that would were joined, so one of them would carry
   into another axis or meet the other. The ranges hold the region in C order
   with the part's axes by their steps, longest first. *)
let source mv s (r : Move.range iarray) =
  let operand = Layout.contiguous (Iarray.of_array s) in
  (* Strides express every movement of a contiguous operand, and every slice. *)
  let whole = Option.get (Layout.move mv operand) in
  let part = Option.get (Layout.move (Slice r) whole) in
  let n = Array.length s and st = Layout.stride operand in
  let step = Layout.stride part in
  let axes = List.init (Layout.rank part) Fun.id in
  let repeats a = Layout.dim whole a > 1 && Layout.stride whole a = 0 in
  let summed = List.filter repeats axes in
  let moving = List.filter (fun a -> step a <> 0) axes in
  let flipped = List.filter (fun a -> step a < 0) moving in
  let base = fst (Layout.span part) in
  let runs =
    List.sort compare
      (List.map (fun a -> (Int.abs (step a), Layout.dim part a)) moving)
  in
  let rec join = function
    | (g, c) :: (g', c') :: rest when g' = g * c -> join ((g, c * c') :: rest)
    | run :: rest -> run :: join rest
    | [] -> []
  in
  let along g k =
    s.(k) > 1 && g mod st k = 0 && g >= st k && g < st k * s.(k)
  in
  (* [c] steps [g] as [(k, t, count)] along operand axes, innermost first. *)
  let rec split (g, c) =
    match List.find_opt (along g) (List.init n Fun.id) with
    | None -> None
    | Some k ->
        let t = g / st k in
        let w = s.(k) / t in
        if (c - 1) * t < s.(k) then Some [ (k, t, c) ]
        else if s.(k) mod t <> 0 || c mod w <> 0 then None
        else Option.map (List.cons (k, t, w)) (split (g * w, c / w))
  in
  let ranges = List.map split (join runs) in
  if List.mem None ranges then None
  else
    let ranges = List.concat_map Option.get ranges in
    let range k : Move.range option =
      let start = if s.(k) = 1 then 0 else base / st k mod s.(k) in
      match List.filter (fun (k', _, _) -> k' = k) ranges with
      | [] -> Some { start; count = 1; step = 1 }
      | [ (_, step, count) ] when start + ((count - 1) * step) < s.(k) ->
          Some { start; count; step }
      | _ -> None
    in
    let region = List.init n range in
    if List.mem None region then None
    else
      let longer a b = compare (Int.abs (step b)) (Int.abs (step a)) in
      Some
        {
          region = Iarray.of_list (List.map Option.get region);
          flipped;
          summed;
          order = List.sort longer moving;
        }
