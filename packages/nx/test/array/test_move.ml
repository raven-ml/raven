(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module M = Nx_array.Move
open Nx_array_gen

let ( let* ) = Option.bind
let guard b = if b then Some () else None
let max_numel = Nx_array.Layout.max_numel

(* The shape a movement gives, by its preconditions *)

let in_axis d i = 0 <= i && i < d

(* Whether [r]'s last element lies in [\[0, d)], without forming it. *)
let ends_in d (r : M.range) =
  let k = r.count - 1 in
  if k = 0 then true
  else if r.step > 0 then k <= (d - 1 - r.start) / r.step
  else r.step <> min_int && k <= r.start / -r.step

let valid_range d (r : M.range) =
  r.step <> 0 && r.count >= 0
  && (r.count = 0 || (in_axis d r.start && ends_in d r))

let valid_window (w : M.window) = w.size >= 1 && w.step >= 1 && w.dilation >= 1

(* The windows of [w] on an axis of extent [d]: none where
   [dilation·(size - 1) + 1] exceeds [d], compared without forming it. *)
let windows d (w : M.window) =
  if d < 1 || (w.size > 1 && w.dilation > (d - 1) / (w.size - 1)) then 0
  else ((d - 1 - (w.dilation * (w.size - 1))) / w.step) + 1

let rec increasing = function
  | (a : M.window) :: (b :: _ as rest) -> a.axis < b.axis && increasing rest
  | _ -> true

(* The shape of [m]'s result on [s], or [None] where [shape] must raise. *)
let expected m s =
  let r = Array.length s in
  let* () = guard (Array.for_all (fun d -> d >= 0) s) in
  let* _ = numel (Iarray.of_array s) in
  let* s' =
    match m with
    | M.Reshape s' ->
        let s' = Iarray.to_array s' in
        let* () = guard (Array.for_all (fun d -> d >= 0) s') in
        let* n = numel (Iarray.of_array s) in
        let* n' = numel (Iarray.of_array s') in
        let* () = guard (n = n') in
        Some s'
    | M.Broadcast s' ->
        let s' = Iarray.to_array s' in
        let off = Array.length s' - r in
        let* () = guard (Array.for_all (fun d -> d >= 0) s' && off >= 0) in
        let* () =
          guard
            (Array.for_all Fun.id
               (Array.mapi (fun i d -> d = 1 || d = s'.(off + i)) s))
        in
        Some s'
    | M.Permute p ->
        (* The entries [>= 0] are distinct axes, and each axis left out has
           extent 1. *)
        let p = Iarray.to_array p in
        let listed = List.filter (fun a -> a >= 0) (Array.to_list p) in
        let* () =
          guard
            (List.for_all (in_axis r) listed
            && List.length (List.sort_uniq compare listed) = List.length listed
            && List.for_all
                 (fun a -> List.mem a listed || s.(a) = 1)
                 (List.init r Fun.id))
        in
        Some (Array.map (fun a -> if a < 0 then 1 else s.(a)) p)
    | M.Slice rs ->
        let rs = Iarray.to_array rs in
        let* () = guard (Array.length rs = r) in
        let* () =
          guard
            (Array.for_all Fun.id
               (Array.mapi (fun i x -> valid_range s.(i) x) rs))
        in
        Some (Array.map (fun (x : M.range) -> x.count) rs)
    | M.Window ws ->
        let ws = Iarray.to_array ws in
        let ws = Array.to_list ws in
        let* () =
          guard
            (increasing ws
            && List.for_all
                 (fun (w : M.window) -> in_axis r w.axis && valid_window w)
                 ws)
        in
        let s' = Array.copy s in
        List.iter (fun (w : M.window) -> s'.(w.axis) <- windows s.(w.axis) w) ws;
        Some
          (Array.append s'
             (Array.of_list (List.map (fun (w : M.window) -> w.size) ws)))
  in
  let* () = guard (Array.length s' <= Nx_array.Layout.max_rank) in
  let* _ = numel (Iarray.of_array s') in
  Some s'

let constructor = function
  | M.Reshape _ -> "reshape"
  | M.Broadcast _ -> "broadcast"
  | M.Permute _ -> "permute"
  | M.Slice _ -> "slice"
  | M.Window _ -> "window"

let constructors = [ "reshape"; "broadcast"; "permute"; "slice"; "window" ]

let law_shape (s, m) =
  let e = expected m s in
  cover "a window longer than its axis"
    (match m with
    | M.Window ws when e <> None ->
        Iarray.exists
          (fun (w : M.window) -> s.(w.axis) > 0 && windows s.(w.axis) w = 0)
          ws
    | _ -> false);
  List.iter
    (fun c ->
      let here = c = constructor m in
      cover (c ^ " accepted") (here && e <> None);
      cover (c ^ " refused") (here && e = None))
    constructors;
  let s = Iarray.of_array s in
  match e with
  | Some s' -> equal iints (Iarray.of_array s') (M.shape m s)
  | None -> raises_match Exn.invalid_arg (fun () -> M.shape m s)

(* Values the interface states, at the bounds *)

type case = {
  name : string;
  m : M.t;
  s : int iarray;
  shape : int iarray option;
}

(* [n] copies of [x]. *)
let make n x = Iarray.init n (Fun.const x)
let r start count step = { M.start; count; step }
let w axis size step dilation = { M.axis; size; step; dilation }
let ok name m s shape = { name; m; s; shape = Some shape }
let refused name m s = { name; m; s; shape = None }

let bounds =
  [
    ok "a window counts its windows and appends its extent"
      (M.Window [| w 1 3 2 2 |])
      [| 2; 11; 4 |] [| 2; 4; 4; 3 |];
    ok "a window whose reach is its axis is one window"
      (M.Window [| w 0 3 1 2 |])
      [| 5 |] [| 1; 3 |];
    ok "a window whose reach passes its axis is no window"
      (M.Window [| w 0 3 1 2 |])
      [| 4 |] [| 0; 3 |];
    ok "a window of the greatest step is one window"
      (M.Window [| w 0 1 max_int 1 |])
      [| 3 |] [| 1; 1 |];
    ok "a dilation whose reach overflows is no window"
      (M.Window [| w 0 3 1 max_int |])
      [| 3 |] [| 0; 3 |];
    ok "a window on an empty axis is no window"
      (M.Window [| w 0 1 2 2 |])
      [| 0 |] [| 0; 1 |];
    refused "a window of size 0" (M.Window [| w 0 0 1 1 |]) [| 3 |];
    ok "windows on the most axes"
      (M.Window [| w 0 1 1 1 |])
      (make 31 1) (make 32 1);
    refused "a window past the most axes"
      (M.Window [| w 0 1 1 1 |])
      (make 32 1);
    ok "a slice of no element may start anywhere"
      (M.Slice [| r 100 0 (-7) |])
      [| 3 |] [| 0 |];
    ok "a slice of one element may take any step"
      (M.Slice [| r 2 1 min_int |])
      [| 4 |] [| 1 |];
    ok "a slice may end on the axis' last element"
      (M.Slice [| r 0 2 3 |])
      [| 4 |] [| 2 |];
    refused "a slice whose step overflows" (M.Slice [| r 1 2 max_int |]) [| 4 |];
    refused "a reversed slice of the least step"
      (M.Slice [| r 3 2 min_int |])
      [| 4 |];
    ok "a reshape to the most axes" (M.Reshape (make 32 1)) [| 1 |] (make 32 1);
    refused "a reshape past the most axes" (M.Reshape (make 33 1)) [| 1 |];
    refused "a reshape whose elements overflow"
      (M.Reshape [| (max_int / 2) + 1; 2 |])
      [| 4 |];
    ok "a reshape to max_numel elements"
      (M.Reshape [| max_numel / 2; 2 |])
      [| max_numel |] [| max_numel / 2; 2 |];
    refused "a reshape past max_numel elements"
      (M.Reshape [| (max_numel / 2) + 1; 2 |])
      [| max_numel + 2 |];
    refused "a reshape of no element to some" (M.Reshape [| 3 |]) [| 0 |];
    refused "a reshape to negative extents whose product matches"
      (M.Reshape [| -2; -3 |])
      [| 6 |];
    ok "a reshape to no element takes other extents up to max_numel"
      (M.Reshape [| max_numel / 2; 2; 0 |])
      [| 0 |] [| max_numel / 2; 2; 0 |];
    refused "a reshape to no element whose other extents pass max_numel"
      (M.Reshape [| (max_numel / 2) + 1; 2; 0 |])
      [| 0 |];
    refused "a reshape to no element whose other extents overflow"
      (M.Reshape [| max_int; 2; 0 |])
      [| 0 |];
    ok "a broadcast of an extent 1 to 0"
      (M.Broadcast [| 0; 3 |])
      [| 1; 3 |] [| 0; 3 |];
    refused "a broadcast past the most axes" (M.Broadcast (make 33 1)) [| 1 |];
    refused "a broadcast whose elements overflow"
      (M.Broadcast [| max_int; 2 |])
      [| 1; 2 |];
    ok "a broadcast to max_numel elements"
      (M.Broadcast [| max_numel / 2; 2 |])
      [| 1; 2 |] [| max_numel / 2; 2 |];
    refused "a broadcast past max_numel elements"
      (M.Broadcast [| (max_numel / 2) + 1; 2 |])
      [| 1; 2 |];
    refused "a broadcast to no element whose other extents pass max_numel"
      (M.Broadcast [| (max_numel / 2) + 1; 2; 0 |])
      [| 1 |];
    refused "a window of an empty argument whose other extents pass max_numel"
      (M.Window [| w 1 1 1 1 |])
      [| 0; 2; (max_numel / 2) + 1 |];
    refused "a permutation whose elements overflow"
      (M.Permute [| 1; 0 |])
      [| max_int; 2 |];
    refused "a permutation of an argument past max_numel elements"
      (M.Permute [| 1; 0 |])
      [| max_numel + 1; 1 |];
    refused "a slice of an empty argument whose other extents pass max_numel"
      (M.Slice [| r 0 0 1; r 0 1 1; r 0 1 1 |])
      [| 0; 1 lsl 27; 1 lsl 27 |];
    ok "a permutation of no axis" (M.Permute [||]) [||] [||];
    ok "a map of no axis to the most axes" (M.Permute (make 32 (-1))) [||]
      (make 32 1);
    refused "a map of no axis past the most axes" (M.Permute (make 33 (-1)))
      [||];
    ok "a map that leaves out every axis of one element" (M.Permute [||])
      [| 1; 1 |] [||];
    ok "a map that adds and leaves out axes of one element"
      (M.Permute [| -1; 2; 0 |])
      [| 3; 1; 4 |] [| 1; 4; 3 |];
    refused "a permutation of an argument past the most axes"
      (M.Permute (Iarray.init 33 Fun.id))
      (make 33 1);
    refused "a permutation of 64 axes"
      (M.Permute (Iarray.init 64 Fun.id))
      (make 64 1);
    refused "a slice of an argument past the most axes"
      (M.Slice (make 40 (r 0 1 1)))
      (make 40 1);
  ]

let test_bound c =
  match c.shape with
  | Some s' -> equal iints s' (M.shape c.m c.s)
  | None -> raises_match Exn.invalid_arg (fun () -> M.shape c.m c.s)

(* A refusal's message starts with the constructor's name, or Move.shape's where
   the argument's shape itself is refused, and names the axis or entry at fault
   where one is: each row's movement, shape, prefix and that phrase. *)
let messages =
  let w axis = { M.axis; size = 1; step = 1; dilation = 1 } in
  [
    ( "a broadcast that neither is 1 nor matches",
      M.Broadcast [| 3; 5 |],
      [| 3; 4 |],
      "Move.Broadcast:",
      Some "axis 1" );
    ( "a broadcast's axis counts from the argument's first",
      M.Broadcast [| 2; 3; 5 |],
      [| 4; 1 |],
      "Move.Broadcast:",
      Some "axis 0" );
    ( "a negative extent",
      M.Reshape [| 2; -3 |],
      [| 6 |],
      "Move.Reshape:",
      Some "axis 1" );
    ( "a repeated axis",
      M.Permute [| 0; 1; 0 |],
      [| 2; 3; 4 |],
      "Move.Permute:",
      Some "entry 2" );
    ( "an axis past the argument",
      M.Permute [| 0; 3 |],
      [| 2; 3 |],
      "Move.Permute:",
      Some "entry 1" );
    ( "an axis of more than one element left out",
      M.Permute [| 1 |],
      [| 2; 3 |],
      "Move.Permute:",
      Some "axis 0" );
    ( "windows out of order",
      M.Window [| w 1; w 0 |],
      [| 3; 3 |],
      "Move.Window:",
      Some "window 1" );
    ( "a step of 0",
      M.Slice [| { M.start = 0; count = 1; step = 0 } |],
      [| 3 |],
      "Move.Slice:",
      Some "axis 0" );
    ( "another number of elements",
      M.Reshape [| 4 |],
      [| 6 |],
      "Move.Reshape:",
      None );
    ( "another number of ranges",
      M.Slice [| { M.start = 0; count = 1; step = 1 } |],
      [| 2; 3 |],
      "Move.Slice:",
      None );
    ( "an argument of a negative extent",
      M.Reshape [| 2 |],
      [| 2; -1 |],
      "Move.shape:",
      Some "axis 1" );
  ]

let test_message (_, m, s, prefix, phrase) =
  match M.shape m (Iarray.of_array s) with
  | _ -> fail "no refusal"
  | exception Invalid_argument msg -> (
      starts_with ~prefix msg;
      match phrase with Some sub -> contains ~sub msg | None -> ())

(* Coverings *)

let law_covers (shape, regions) =
  let held = coverage shape regions in
  let tiles = Array.for_all (( = ) 1) held in
  let whole =
    Array.exists
      (Array.for_all2 (fun d (x : M.range) -> x.count = d) shape)
      regions
  in
  let has f = Array.exists (Array.exists f) regions in
  let cut i =
    Array.exists
      (fun (r : M.range array) ->
        Array.for_all (fun (x : M.range) -> x.count > 0) r
        && r.(i).count < shape.(i))
      regions
  in
  let cuts = List.length (List.filter cut (axes shape)) in
  cover "tile" tiles;
  cover "tile along four axes" (tiles && cuts = 4);
  cover "tile along five axes or more" (tiles && cuts >= 5);
  cover "tile by residues"
    (tiles && has (fun (x : M.range) -> x.count > 1 && x.step > 1));
  cover "overlap, as many indices as the shape"
    (Array.exists (fun n -> n > 1) held
    && Array.fold_left ( + ) 0 held = Array.length held);
  cover "leave a gap" (Array.exists (( = ) 0) held);
  cover "a region of no index" (has (fun (x : M.range) -> x.count = 0));
  cover "a range backwards" (has (fun (x : M.range) -> x.step < 0));
  cover "a range of one element stepping past 1"
    (has (fun (x : M.range) -> x.count = 1 && x.step > 1));
  let covers =
    M.covers (Iarray.of_array shape) (Array.map Iarray.of_array regions)
  in
  if whole || tiles then
    satisfies
      ~claim:
        "covers, since a region holds every index or the regions tile the shape"
      bool Fun.id covers
  else
    satisfies
      ~claim:"does not cover, since an index lies in no region or in two"
      (array int)
      (fun _ -> not covers)
      held

let near_tilings =
  Gen.with_pp
    (fun ppf (s, rs) ->
      Format.fprintf ppf "%a of %d regions %s" pp_ints s (Array.length rs)
        (String.concat " "
           (Array.to_list
              (Array.map
                 (fun r ->
                   String.concat ","
                     (Array.to_list
                        (Array.map
                           (fun (x : M.range) ->
                             Printf.sprintf "%d+%d*%d" x.start x.count x.step)
                           r)))
                 rs))))
    near_tiling

(* Regions near a tiling with up to three regions of any steps among them. *)
let mixed =
  let open Gen in
  let* shape, regions = near_tiling in
  let region =
    let rec go i acc =
      if i < 0 then constant (Array.of_list acc)
      else
        let* x = range shape.(i) in
        go (i - 1) (x :: acc)
    in
    go (Array.length shape - 1) []
  in
  (* Two elements of a step of 2 or 3 along each axis that holds them. *)
  let stepped =
    let rec go i acc =
      if i < 0 then constant (Array.of_list acc)
      else
        let d = shape.(i) in
        let* step = int_range 2 3 in
        let* x =
          if d <= step then constant { M.start = 0; count = d; step = 1 }
          else
            let+ start = int_range 0 (d - 1 - step) in
            { M.start; count = 2; step }
        in
        go (i - 1) (x :: acc)
    in
    go (Array.length shape - 1) []
  in
  let+ more = array ~size:(int_range 0 3) (one_of [ region; stepped ]) in
  (shape, Array.append regions more)

(* Two ranges of one axis, each of more than one element, of different step
   sizes and spans that overlap: the pair covers takes to meet. *)
let steps_differ (regions : M.range array array) =
  let span (x : M.range) =
    let last = x.start + ((x.count - 1) * x.step) in
    (min x.start last, max x.start last)
  in
  Array.exists
    (fun a ->
      Array.exists
        (fun b ->
          let found = ref false in
          Array.iteri
            (fun i (x : M.range) ->
              let y = b.(i) in
              let lx, hx = span x and ly, hy = span y in
              if x.count > 1 && y.count > 1 && abs x.step <> abs y.step
                 && lx <= hy && ly <= hx
              then found := true)
            a;
          !found)
        regions)
    regions

let law_covers_sound (shape, regions) =
  let got =
    M.covers (Iarray.of_array shape) (Array.map Iarray.of_array regions)
  in
  cover "true" got;
  cover "false" (not got);
  cover "steps of two sizes overlap along an axis"
    (steps_differ regions);
  if got then
    satisfies ~claim:"every index lies in a region" (array int)
      (Array.for_all (fun n -> n >= 1))
      (coverage shape regions)

(* Regions of one axis that tile it, two of them of different step sizes whose
   spans overlap. *)
let uneven_steps : (string * int * M.range list) list =
  [
    ( "{0, 3} and {1, 2}",
      4,
      [
        { start = 0; count = 2; step = 3 }; { start = 1; count = 2; step = 1 };
      ] );
    ( "{0}, {2, 3} and {1, 4}",
      5,
      [
        { start = 0; count = 1; step = 1 };
        { start = 2; count = 2; step = 1 };
        { start = 1; count = 2; step = 3 };
      ] );
  ]

let test_uneven_steps (_, d, ranges) =
  let regions = Array.of_list (List.map (fun x -> [| x |]) ranges) in
  equal ~msg:"regions at each index" (array int) (Array.make d 1)
    (coverage [| d |] regions);
  is_false ~msg:"covers"
    (M.covers [| d |] (Array.map Iarray.of_array regions))

let test_covers_misfit () =
  raises_match
    (Exn.invalid_arg ~sub:"does not fit")
    (fun () ->
      ignore
        (M.covers [| 2 |] [| [| { M.start = 1; count = 2; step = 1 } |] |]))

(* Telling 4096 blocks tile a shape takes more than a GPU's fill of 1 MiB,
   and less than its fill of 16 GiB. *)
let test_covers_fill () =
  let block i : M.range iarray =
    [|
      { M.start = 4 * (i / 64); count = 4; step = 1 };
      { M.start = 16 * (i mod 64); count = 16; step = 1 };
    |]
  in
  let covers ?fill () =
    M.covers ?fill [| 256; 1024 |] (Array.init 4096 block)
  in
  is_true ~msg:"without a fill" (covers ());
  is_true ~msg:"against 16 GiB" (covers ~fill:(1 lsl 34) ());
  is_false ~msg:"against 1 MiB" (covers ~fill:(1 lsl 20) ())

let tests =
  [
    group "shape"
      [
        prop ~count:1000
          "is the result's shape, and raises iff a precondition fails"
          shape_and_move law_shape;
        cases "states the bounds" ~id:(fun c -> c.name) bounds test_bound;
        cases
          "a refusal starts with the constructor's name and names the axis or \
           entry at fault"
          ~id:(fun (n, _, _, _, _) -> n)
          messages test_message;
      ];
    group "covers"
      [
        prop ~count:1000
          "is whether a region holds every index or each index lies in one \
           region, where stepped ranges of an axis share their step"
          near_tilings law_covers;
        prop ~count:600 "is true only where every index lies in a region"
          (Gen.with_pp
             (fun ppf (s, rs) ->
               Format.fprintf ppf "%a of %d regions" pp_ints s
                 (Array.length rs))
             mixed)
          law_covers_sound;
        cases "takes steps of two sizes whose spans overlap to meet"
          ~id:(fun (n, _, _) -> n)
          uneven_steps test_uneven_steps;
        test "a region past the shape raises" test_covers_misfit;
        test "is false where telling takes longer than the fill"
          test_covers_fill;
      ];
  ]

let () = exit (run "nx_array.move" tests)
