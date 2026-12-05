(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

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

let common b c =
  let shares = Array.map2 shared b c in
  if Array.for_all Option.is_some shares then Some (Array.map Option.get shares)
  else None

let meet b c = Array.for_all2 (fun x y -> Option.is_some (shared x y)) b c

(* Sources *)

type source = {
  region : Move.range iarray;
  flipped : int list;
  summed : int list;
  order : int list;
}

let strides s =
  let st = Array.make (Array.length s) 1 in
  for k = Array.length s - 2 downto 0 do
    st.(k) <- st.(k + 1) * s.(k + 1)
  done;
  st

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

(* [mv] as an affine map of indices, [(o, h)]: its result's element at [i] is
   its operand's at offset [o + Σ h.(a) i.(a)] in C order. A broadcast repeats
   an element along each axis of [h.(a) = 0], and windows that share elements
   read one at several indices. *)
let affine (mv : Move.t) s =
  let st = strides s in
  match mv with
  | Reshape s' -> (0, strides (Iarray.to_array s'))
  | Permute p ->
      let h a = if a < 0 then 0 else st.(a) in
      (0, Array.map h (Iarray.to_array p))
  | Slice rs ->
      let rs = Iarray.to_array rs in
      let o = ref 0 in
      Array.iteri (fun k (r : Move.range) -> o := !o + (st.(k) * r.start)) rs;
      (!o, Array.mapi (fun k (r : Move.range) -> st.(k) * r.step) rs)
  | Broadcast b ->
      let lead = Iarray.length b - Array.length s in
      let h i = if i < lead || s.(i - lead) = 1 then 0 else st.(i - lead) in
      (0, Array.init (Iarray.length b) h)
  | Window ws ->
      (* An axis by its windows' step, then each window's taps by its
         dilation. *)
      let ws = Iarray.to_list ws in
      let h k =
        match List.find_opt (fun (w : Move.window) -> w.axis = k) ws with
        | Some w -> st.(k) * w.step
        | None -> st.(k)
      in
      let tap (w : Move.window) = st.(w.axis) * w.dilation in
      ( 0,
        Array.append
          (Array.init (Array.length s) h)
          (Array.of_list (List.map tap ws)) )

(* The part at [r] reads the operand at the offsets [base + Σ j.(a) g.(a)], a
   step [g.(a) = h.(a) r.(a).step] for each axis [a] of more than one element
   that moves. Its normal form flips each negative step, adding its run to
   [base], sorts the steps, and joins each to the next where that one is its
   whole run, as row [0] of a [[4; 6]] array reshaped [[2; 3; 4]] joins a step
   of 1 by 4 and one of 4 by 3 into one run of 12. A run of [c] steps [g] moves
   along the one axis [k] with [g = t st.(k)] and [t < s.(k)]. Where its steps
   span the axis or more, as [(c - 1) t >= s.(k)], it is runs of [w] steps along
   [k], where [w t = s.(k)], a step [st.(k - 1)] apart along the next axis out,
   which splits in turn: the run of 12 is two of 6, [x[0:2]]. The part reads
   each element of one region once exactly where each axis of the operand then
   holds at most one range, within the axis: two ranges along one axis never
   chain, as two runs that would were joined, so one of them would carry into
   another axis or meet the other. The ranges hold the region in C order with
   the part's axes by their steps, longest first. *)
let source mv s (r : Move.range iarray) =
  let o, h = affine mv s in
  let st = strides s and r = Iarray.to_array r and n = Array.length s in
  let s' = Move.shape mv (Iarray.of_array s) in
  let axes = List.init (Array.length r) Fun.id in
  let summed = List.filter (fun a -> h.(a) = 0 && Iarray.get s' a > 1) axes in
  let moving = List.filter (fun a -> h.(a) <> 0 && r.(a).count > 1) axes in
  let step a = h.(a) * r.(a).step in
  let flipped = List.filter (fun a -> step a < 0) moving in
  let base = ref o in
  Array.iteri (fun a (x : Move.range) -> base := !base + (h.(a) * x.start)) r;
  List.iter (fun a -> base := !base + (step a * (r.(a).count - 1))) flipped;
  let runs =
    List.sort compare
      (List.map (fun a -> (Int.abs (step a), r.(a).count)) moving)
  in
  let rec join = function
    | (g, c) :: (g', c') :: rest when g' = g * c -> join ((g, c * c') :: rest)
    | run :: rest -> run :: join rest
    | [] -> []
  in
  let along g k =
    s.(k) > 1 && g mod st.(k) = 0 && g >= st.(k) && g < st.(k) * s.(k)
  in
  (* [c] steps [g] as [(k, t, count)] along operand axes, innermost first. *)
  let rec split (g, c) =
    match List.find_opt (along g) (List.init n Fun.id) with
    | None -> None
    | Some k ->
        let t = g / st.(k) in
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
      let start = !base / st.(k) mod s.(k) in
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
