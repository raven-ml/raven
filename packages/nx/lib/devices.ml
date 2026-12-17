(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type host = |

(* A set is its devices, and holds the placement of each alone and of them all:
   [ones] and [whole], written once inside [make] before the set escapes and
   never after. *)
type set = {
  number : int;
  rigs : Rig.t array;
  kernels : (module Nx_kernel.S) option;
  mutable ones : place array;
  mutable whole : place;
}

(* [size] devices of [set] from [first] on, one of them or all, and the cuts of
   a value over them, sorted by axis, none over one device. *)
and place = { set : set; first : int; size : int; cuts : cut list }

(* The devices are in C order over a mesh, so device [i]'s coordinate along a
   mesh axis is a digit of [i]: [i / stride mod extent]. A cut of [axis] gives
   device [i] the tile that its digits [over], the major first, number. *)
and cut = { axis : int; over : digit list }
and digit = { stride : int; extent : int }

(* The terms of a sum are the tiles of a cut of this axis, below every axis of a
   value. *)
let terms = -1

(* The brand is phantom: every set and placement is one of these records at
   every brand. *)
type 'd t = set
type 'd placement = place
type mesh_rt = { mesh_set : set; names : string array; extents : int array }
type 'd mesh = mesh_rt

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

let make number rigs kernels =
  let size = Array.length rigs in
  let rec s = { number; rigs; kernels; ones = [||]; whole }
  and whole = { set = s; first = 0; size; cuts = [] } in
  s.ones <- Array.init size (fun k -> { s.whole with first = k; size = 1 });
  if size = 1 then s.whole <- s.ones.(0);
  s

let cpu : (module Nx_kernel.S) = (module Nx_cpu)
let host = make 0 [| Rig.host |] (Some cpu)
let next = Atomic.make 1

let mint ~by ?kernels ds =
  let rigs = Array.of_list ds in
  if Array.length rigs = 0 then
    invalid_argf "%s: a device set needs a device" by;
  Array.iteri
    (fun i d ->
      for j = 0 to i - 1 do
        if Rig.equal rigs.(j) d then
          invalid_argf "%s: %s appears twice" by (Rig.name d)
      done)
    rigs;
  let kernels =
    match kernels with
    | Some (module K : Nx_kernel.S) as k ->
        Array.iter
          (fun d ->
            if not (K.computes_on d) then
              invalid_argf "%s: %s does not compute on %s" by K.name
                (Rig.name d))
          rigs;
        k
    | None -> if Array.for_all Rig.runs_on_host rigs then Some cpu else None
  in
  make (Atomic.fetch_and_add next 1) rigs kernels

let number s = s.number
let count s = Array.length s.rigs

(* The brands of one set name one set: the cast holds there. *)
let same (type d e) (s : d t) (s' : e t) : (d, e) Type.eq option =
  if s.number = s'.number then Some (Obj.magic Type.Equal : (d, e) Type.eq)
  else None

let position s d = Array.find_index (Rig.equal d) s.rigs
let kernels s = s.kernels

(* A set prints as its devices, without its number: that counts the sets the
   process minted before it, which a value does not depend on. *)
let pp ppf s =
  if s.number = 0 then Format.pp_print_string ppf "host"
  else
    Format.fprintf ppf "set [%a]"
      (Format.pp_print_list
         ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
         (fun ppf d -> Format.pp_print_string ppf (Rig.name d)))
      (Array.to_list s.rigs)

(* Placements

   A placement is one device of a set, or all of them, and the cuts of a value
   over them. *)

let one s k =
  if k < 0 || k >= count s then
    invalid_arg
      (Printf.sprintf "Devices.one: no device %d in a set of %d" k (count s));
  s.ones.(k)

let on s = s.whole

let check_axis by axis =
  if axis < 0 || axis >= Nx_array.Layout.max_rank then
    invalid_argf "%s: axis %d is not in [0, %d)" by axis
      Nx_array.Layout.max_rank

let set p = p.set
let size p = p.size
let nth p j = p.set.ones.(p.first + j)
let rig p j = p.set.rigs.(p.first + j)
let bare p = Option.is_none p.set.kernels
let on_host_set p = p.set.number = host.number

let index p here =
  let j = here.first - p.first in
  if p.set == here.set && j >= 0 && j < p.size then j else -1

(* Whether [p] and [q] have the same devices. *)
let lie_alike p q = p.set == q.set && p.first = q.first && p.size = q.size
let equal p q = p == q || (lie_alike p q && p.cuts = q.cuts)

(* Cuts

   A cut is the digits of a device's position that number its tile. A digit
   means the same beside any others, so a cut is dropped or moved without a look
   at the rest. [over] is never empty: an axis of one tile has no cut. *)

(* The digits that cut [axis], none where it is whole. *)
let rec over axis = function
  | c :: cuts -> if c.axis = axis then c.over else over axis cuts
  | [] -> []

let rec without axis = function
  | c :: cuts -> if c.axis = axis then cuts else c :: without axis cuts
  | [] -> []

let rec insert c = function
  | c' :: cuts when c'.axis < c.axis -> c' :: insert c cuts
  | cuts -> c :: cuts

(* Digits next to each other, the major first, count as one. *)
let rec merge = function
  | d :: d' :: rest when d.stride = d'.stride * d'.extent ->
      merge ({ d' with extent = d.extent * d'.extent } :: rest)
  | d :: rest -> d :: merge rest
  | [] -> []

(* [cuts], none of [axis], and the cut of [axis] over [digits]. *)
let add axis digits cuts =
  match merge digits with [] -> cuts | over -> insert { axis; over } cuts

(* Whether one mesh has all of the digits of [cuts] as axes, each once: in order
   of their strides, each ends at or before the next. *)
let one_mesh cuts =
  let rec apart = function
    | d :: (d' :: _ as rest) ->
        d'.stride mod (d.stride * d.extent) = 0 && apart rest
    | [ _ ] | [] -> true
  in
  let by_stride d d' = Int.compare d.stride d'.stride in
  apart (List.sort by_stride (List.concat_map (fun c -> c.over) cuts))

(* [p]'s devices with [cuts]: [p] itself where they are its own. *)
let with_cuts p cuts =
  if cuts = p.cuts then p
  else if cuts = [] then p.set.whole
  else { p with cuts }

let tiles_over over = List.fold_left (fun n d -> n * d.extent) 1 over
let tiles p axis = tiles_over (over axis p.cuts)

let cuts p =
  let cut c =
    if c.axis = terms then None else Some (c.axis, tiles_over c.over)
  in
  List.filter_map cut p.cuts

let whole p = p.cuts = []
let group p = tiles p terms
let partial p = List.exists (fun c -> c.axis = terms) p.cuts

(* What each device holds *)

let digit d j = j / d.stride mod d.extent

(* The tile that the device at [j] holds of a cut over [over]. *)
let rec tile over j =
  match over with
  | d :: rest -> (digit d j * tiles_over rest) + tile rest j
  | [] -> 0

let term p j = tile (over terms p.cuts) j

(* The first device with [j]'s digits in every cut has [0] for the others. *)
let leader p j =
  let keep i d = i + (digit d j * d.stride) in
  List.fold_left (fun i c -> List.fold_left keep i c.over) 0 p.cuts

(* Tile [j] of [t] along an axis of extent [n]: the [n / t] elements after those
   of the tiles before it, one more where [j < n mod t]. Of 5 over 3, tiles hold
   2, 2 and 1; of 2 over 3, 1, 1 and none. *)
let range n t j =
  let q = n / t and r = n mod t in
  {
    Nx_array.Move.start = (j * q) + Int.min j r;
    count = (q + if j < r then 1 else 0);
    step = 1;
  }

(* [w], whole along each axis of [shape], cut by each of the cuts given. *)
let rec cut_window w shape j = function
  | { axis; over } :: cuts ->
      if axis <> terms then
        w.(axis) <- range shape.(axis) (tiles_over over) (tile over j);
      cut_window w shape j cuts
  | [] -> w

let window p shape j =
  cut_window (Array.map (fun n -> range n 1 0) shape) shape j p.cuts

let check_rank ~by p rank =
  match p.cuts with
  | [] -> ()
  | cuts ->
      let check c =
        if c.axis >= rank then
          invalid_argf "%s: axis %d is cut and the shape has rank %d" by c.axis
            rank
      in
      List.iter check cuts

(* Other cuts *)

let closed p = if partial p then with_cuts p (without terms p.cuts) else p

let rec filter_map_cuts f = function
  | c :: cuts -> (
      let cuts = filter_map_cuts f cuts in
      if c.axis = terms then c :: cuts
      else
        match f c.axis (tiles_over c.over) with
        | Some axis -> insert { c with axis } cuts
        | None -> cuts)
  | [] -> []

let filter_map f p = with_cuts p (filter_map_cuts f p.cuts)

let uncut ?axis p =
  match axis with
  | Some axis -> with_cuts p (without axis p.cuts)
  | None -> filter_map (fun _ _ -> None) p

(* The terms are numbered as the tiles of the cut undone: in C order of their
   windows' first indices. *)
let sum p ~axis =
  let digits = over terms p.cuts @ over axis p.cuts in
  with_cuts p (add terms digits (without terms (without axis p.cuts)))

let unsum p ~axis =
  if tiles p axis > 1 then
    invalid_argf "Devices.unsum: axis %d is cut already" axis;
  with_cuts p (add axis (over terms p.cuts) (without terms p.cuts))

let union p q =
  (* Whether [q]'s devices are among [p]'s and [p] puts the whole on each. *)
  let covers p q =
    whole p && p.set == q.set && p.first <= q.first
    && q.first + q.size <= p.first + p.size
  in
  if covers q p then Some p
  else if covers p q then Some q
  else if lie_alike p q then
    let alike c =
      match over c.axis p.cuts with [] -> true | over -> over = c.over
    in
    let join cuts c = if over c.axis cuts = [] then insert c cuts else cuts in
    let cuts = List.fold_left join p.cuts q.cuts in
    if List.for_all alike q.cuts && one_mesh cuts then Some (with_cuts p cuts)
    else None
  else None

(* Meshes

   A mesh names the digits: an axis's stride is the product of the extents after
   it. *)

let mesh_v ~by s axes =
  let names = Array.of_list (List.map fst axes)
  and extents = Array.of_list (List.map snd axes) in
  if Array.exists (fun e -> e < 1) extents then
    invalid_argf "%s: a mesh extent is not positive" by;
  if Array.fold_left ( * ) 1 extents <> count s then
    invalid_argf
      "%s: the mesh's extents do not multiply to the set's %d devices" by
      (count s);
  Array.iteri
    (fun i n ->
      for j = 0 to i - 1 do
        if String.equal names.(j) n then
          invalid_argf "%s: the mesh names %S twice" by n
      done)
    names;
  { mesh_set = s; names; extents }

let mesh ~by ?(sums = []) m cuts =
  let index name =
    match Array.find_index (String.equal name) m.names with
    | Some g -> g
    | None -> invalid_argf "%s: the mesh has no axis %S" by name
  in
  let after g = Array.sub m.extents (g + 1) (Array.length m.extents - g - 1) in
  let digit g =
    { stride = Array.fold_left ( * ) 1 (after g); extent = m.extents.(g) }
  in
  let cuts =
    List.map
      (fun (axis, names) ->
        check_axis by axis;
        (axis, List.map index names))
      cuts
  in
  let cuts = (terms, List.map index sums) :: cuts in
  let distinct l = List.length (List.sort_uniq Int.compare l) = List.length l in
  if not (distinct (List.map fst cuts) && distinct (List.concat_map snd cuts))
  then invalid_argf "%s: an axis is cut twice" by;
  let cut cuts (axis, over) =
    let digits = List.filter (fun d -> d.extent > 1) (List.map digit over) in
    add axis digits cuts
  in
  with_cuts m.mesh_set.whole (List.fold_left cut [] cuts)

let split ~by ~axis s =
  check_axis by axis;
  let extent = count s in
  if extent = 1 then s.whole
  else { s.whole with cuts = [ { axis; over = [ { stride = 1; extent } ] } ] }

(* Printing

   A placement prints as a mesh that makes it, read back from its digits: the
   names and the order its author gave are gone. *)

(* The mesh of [p]'s digits, and the axes of it that each of [p]'s cuts is over:
   an axis per digit, and one for the copies beside, between and after them. *)
let mesh_of p =
  let rec axes n = function
    | [] -> if n = 1 then [] else [ { stride = 1; extent = n } ]
    | d :: rest as ds ->
        let top = d.stride * d.extent in
        if top < n then { stride = top; extent = n / top } :: axes top ds
        else d :: axes d.stride rest
  in
  let by_stride d d' = Int.compare d'.stride d.stride in
  let digits = List.concat_map (fun c -> c.over) p.cuts in
  let axes = axes p.size (List.sort by_stride digits) in
  let index d = Option.get (List.find_index (( = ) d) axes) in
  let cut c = (c.axis, List.map index c.over) in
  let sums, cuts = List.partition (fun c -> c.axis = terms) p.cuts in
  ( List.map (fun d -> d.extent) axes,
    List.concat_map (fun c -> snd (cut c)) sums,
    List.map cut cuts )

let pp_list sep pp ppf l =
  let pp_sep ppf () = Format.pp_print_string ppf sep in
  Format.pp_print_list ~pp_sep pp ppf l

let pp_placement ppf p =
  let pf = Format.fprintf and int = Format.pp_print_int in
  let name ppf j = Format.pp_print_string ppf (Rig.name (rig p j)) in
  let devices ppf =
    pf ppf "[%a]" (pp_list "; " name) (List.init p.size Fun.id)
  in
  match mesh_of p with
  | _ when p.size = 1 -> name ppf 0
  | _, [], [] -> pf ppf "on %t" devices
  | [ _ ], _ :: _, _ -> pf ppf "partial %t" devices
  | [ _ ], [], (axis, _) :: _ -> pf ppf "split ~axis:%d %t" axis devices
  | extents, sums, cuts ->
      pf ppf "mesh %a %t" (pp_list "x" int) extents devices;
      if sums <> [] then pf ppf " ~partial:%a" (pp_list "," int) sums;
      List.iter
        (fun (a, over) -> pf ppf " ~axis:%d/%a" a (pp_list "," int) over)
        cuts

let pp_call ppf p =
  let pf = Format.fprintf in
  let list pp ppf = function
    | [] -> pf ppf "[]"
    | l -> pf ppf "[ %a ]" (pp_list "; " pp) l
  in
  let name ppf g = pf ppf "\"g%d\"" g in
  let axis ppf (g, e) = pf ppf "(%a, %d)" name g e in
  let cut ppf (a, over) = pf ppf "(%d, %a)" a (list name) over in
  match mesh_of p with
  | _ when p.size < count p.set ->
      pf ppf "Placement.device s %s" (Rig.name (rig p 0))
  | _, [], [] -> pf ppf "Placement.on s"
  | [ _ ], [], [ (a, _) ] -> pf ppf "Placement.split ~axis:%d s" a
  | extents, sums, cuts ->
      let axes = List.mapi (fun g e -> (g, e)) extents in
      if sums = [] then
        pf ppf "Placement.mesh (Mesh.v s %a) %a" (list axis) axes (list cut)
          cuts
      else
        pf ppf "Placement.partial (Mesh.v s %a) %a %a" (list axis) axes
          (list name) sums (list cut) cuts
