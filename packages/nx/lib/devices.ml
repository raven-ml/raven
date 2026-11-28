(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type host = |

(* A set at run time. [ones] and [whole] are its placements, written once inside
   [make] before the set escapes and never after. *)
type set = {
  number : int;
  rigs : Rig.t array;
  kernels : (module Nx_kernel.S) option;
  mutable ones : place array;
  mutable whole : place;
}

and place = { set : set; grid : Grid.t }

(* The brand is phantom: every set and placement is one of these records at
   every brand. *)
type 'd t = set
type 'd placement = place
type mesh_rt = { mesh_set : set; names : string array; extents : int array }
type 'd mesh = mesh_rt

let invalid_argf fmt = Format.kasprintf invalid_arg fmt
let positions n = Array.init n Fun.id

let whole_grid n =
  if n = 1 then Grid.device 0
  else
    match Grid.v ~devices:(positions n) ~extents:[| n |] ~cuts:[||] ~sums:[||] with
    | Ok g -> g
    | Error e -> invalid_arg e

let make number rigs kernels =
  let rec s =
    {
      number;
      rigs;
      kernels;
      ones = [||];
      whole = { set = s; grid = Grid.device 0 };
    }
  in
  s.ones <-
    Array.init (Array.length rigs) (fun k -> { set = s; grid = Grid.device k });
  s.whole <-
    (if Array.length rigs = 1 then s.ones.(0)
     else { set = s; grid = whole_grid (Array.length rigs) });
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

let rig s k =
  if k < 0 || k >= count s then
    invalid_arg
      (Printf.sprintf "Devices.rig: no device %d in a set of %d" k (count s));
  s.rigs.(k)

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

(* Placements *)

let one s k =
  if k < 0 || k >= count s then
    invalid_arg
      (Printf.sprintf "Devices.one: no device %d in a set of %d" k (count s));
  s.ones.(k)

let on s = s.whole

(* [s]'s placement of [g]: its preallocated one where there is one. *)
let normal s g =
  match Grid.one g with
  | Some k -> s.ones.(k)
  | None -> if Grid.equal g s.whole.grid then s.whole else { set = s; grid = g }

let v ~by s g =
  Array.iter
    (fun k ->
      if k >= count s then
        invalid_argf "%s: the grid names device %d of a set of %d" by k
          (count s))
    (Grid.devices g);
  normal s g

let check_axis by axis =
  if axis < 0 || axis >= Nx_array.Layout.max_rank then
    invalid_argf "%s: axis %d is not in [0, %d)" by axis
      Nx_array.Layout.max_rank

let split ~by ~axis s =
  check_axis by axis;
  let n = count s in
  if n = 1 then s.ones.(0)
  else
    match
      Grid.v ~devices:(positions n) ~extents:[| n |]
        ~cuts:[| (axis, [| 0 |]) |]
        ~sums:[||]
    with
    | Ok g -> normal s g
    | Error e -> invalid_argf "%s: %s" by e

let mesh ~by ?(sums = []) m cuts =
  let s = m.mesh_set in
  let axis_of name =
    match Array.find_index (String.equal name) m.names with
    | Some g -> g
    | None -> invalid_argf "%s: the mesh has no axis %S" by name
  in
  let sums = Array.of_list (List.map axis_of sums) in
  let cuts =
    Array.of_list
      (List.map
         (fun (axis, names) ->
           check_axis by axis;
           (axis, Array.of_list (List.map axis_of names)))
         cuts)
  in
  match Grid.v ~devices:(positions (count s)) ~extents:m.extents ~cuts ~sums with
  | Ok g -> normal s g
  | Error e -> invalid_argf "%s: %s" by e

let set p = p.set
let grid p = p.grid
let bare p = Option.is_none p.set.kernels
let device p = Grid.one p.grid
let on_host_set p = p.set.number = host.number

let equal p q =
  p == q || (p.set.number = q.set.number && Grid.equal p.grid q.grid)

let window ~by p shape i =
  match Grid.window p.grid shape i with
  | Ok w -> w
  | Error e -> invalid_argf "%s: %s" by e

let uncut ?axis p =
  match axis with
  | None ->
      if not (Grid.is_cut p.grid || Grid.is_partial p.grid) then p
      else
        let whole g (axis, _) = Grid.uncut g ~axis in
        normal p.set
          (Array.fold_left whole (Grid.closed p.grid) (Grid.cuts p.grid))
  | Some axis ->
      if
        Grid.is_cut p.grid
        && Array.exists (fun (a, _) -> a = axis) (Grid.cuts p.grid)
      then normal p.set (Grid.uncut p.grid ~axis)
      else p

let closed p =
  if Grid.is_partial p.grid then normal p.set (Grid.closed p.grid) else p

let partial p = Grid.is_partial p.grid

let pp_placement ppf p =
  Grid.pp
    (fun ppf k -> Format.pp_print_string ppf (Rig.name p.set.rigs.(k)))
    ppf p.grid

let shift_axes ~by p n =
  let g = p.grid in
  Array.iter
    (fun (a, _) ->
      if a + n < 0 || a + n >= Nx_array.Layout.max_rank then
        invalid_argf "%s: %a cuts axis %d, and a layout has no axis %d" by
          pp_placement p a (a + n))
    (Grid.cuts g);
  if not (Grid.is_cut g) then p else normal p.set (Grid.map_axes (( + ) n) g)

(* Meshes *)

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
