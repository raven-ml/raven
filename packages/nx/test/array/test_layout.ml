(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module L = Nx_array.Layout
module M = Nx_array.Move
open Nx_array_gen

let ( let* ) = Result.bind

(* An iarray equal to another only as the same value. *)
let same = Testable.make ~pp:pp_iints ~equal:( == )
let distinct ps = List.length (List.sort_uniq compare ps) = List.length ps
let check b reason = if b then Ok () else Error reason

(* [m]'s map from an index of its result to an index of its argument of shape
   [s], as Move's interface states it. *)
let source m s idx =
  let r = Array.length s in
  match m with
  | M.Reshape s' ->
      let s' = Iarray.to_array s' in
      let k = ref 0 in
      Array.iteri (fun i j -> k := (!k * s'.(i)) + j) idx;
      let src = Array.make r 0 in
      for i = r - 1 downto 0 do
        src.(i) <- !k mod s.(i);
        k := !k / s.(i)
      done;
      src
  | M.Broadcast s' ->
      let s' = Iarray.to_array s' in
      let off = Array.length s' - r in
      Array.init r (fun i -> if s.(i) = 1 then 0 else idx.(off + i))
  | M.Permute p ->
      (* An axis left out has one element, at index 0. *)
      let p = Iarray.to_array p in
      let src = Array.make r 0 in
      Array.iteri (fun i a -> if a >= 0 then src.(a) <- idx.(i)) p;
      src
  | M.Slice rs ->
      let rs = Iarray.to_array rs in
      Array.init r (fun i -> rs.(i).start + (idx.(i) * rs.(i).step))
  | M.Window ws ->
      let ws = Iarray.to_array ws in
      let src = Array.sub idx 0 r in
      Array.iteri
        (fun j (w : M.window) ->
          src.(w.axis) <- (idx.(w.axis) * w.step) + (idx.(r + j) * w.dilation))
        ws;
      src

(* Whether strides express the positions [t] gives the indices of [s]: the
   offset and strides are forced by the index 0 and the unit indices, so the one
   candidate is checked against every index. *)
let expressible s t =
  match indices s with
  | [] -> true
  | idxs ->
      let r = Array.length s in
      let zero = Array.make r 0 in
      let o = t zero in
      let st =
        Array.init r (fun i ->
            if s.(i) < 2 then 0
            else
              let e = Array.copy zero in
              e.(i) <- 1;
              t e - o)
      in
      List.for_all
        (fun idx ->
          let p = ref o in
          Array.iteri (fun i j -> p := !p + (j * st.(i))) idx;
          !p = t idx)
        idxs

(* Whether [l] is in canonical form: an extent-1 axis has stride 0, and a layout
   with no element has offset 0 and every stride 0. *)
let canonical l =
  let s = L.shape l and st = L.strides l in
  let unit_axes = Iarray.for_all2 (fun d t -> d <> 1 || t = 0) s st in
  if L.numel l = 0 then
    unit_axes && L.offset l = 0 && Iarray.for_all (( = ) 0) st
  else unit_axes

(* Construction, by the interface *)

let max_numel = L.max_numel

let add a b =
  match (a, b) with
  | Some a, Some b ->
      let c = a + b in
      if a >= 0 = (b >= 0) && c >= 0 <> (a >= 0) then None else Some c
  | _ -> None

(* Whether [(d - 1)·|t|], the reach of an axis, fits in an [int]. *)
let fits d t = d <= 1 || (t <> min_int && abs t <= max_int / (d - 1))

(* The offset and strides [v] makes of its arguments, or why it must raise:
   the end of the span, one past the greatest position, is at most
   [max_numel]. *)
let v_reference s strides offset =
  let r = Iarray.length s in
  let* () = check (r <= L.max_rank) "too many axes" in
  let* () = check (Iarray.for_all (fun d -> d >= 0) s) "a negative extent" in
  let* () = check (numel s <> None) "too many elements" in
  let* () = check (Iarray.length strides = r) "strides of another length" in
  let* () = check (Iarray.for_all2 fits s strides) "an axis' reach overflows" in
  if numel s = Some 0 then Ok (0, Iarray.init r (Fun.const 0))
  else
    let reach f =
      Iarray.fold_left add (Some offset)
        (Iarray.map2 (fun d t -> Some ((d - 1) * f t)) s strides)
    in
    let* () =
      match (reach (min 0), reach (max 0)) with
      | Some lo, Some hi when lo >= 0 && hi < max_numel -> Ok ()
      | Some lo, Some _ when lo >= 0 -> Error "a span past max_numel"
      | Some _, Some _ | None, _ -> Error "a negative position"
      | Some _, None -> Error "a span past max_numel"
    in
    Ok (offset, Iarray.map2 (fun d t -> if d = 1 then 0 else t) s strides)

(* Arguments of [v] about the bounds it checks. *)
let v_args =
  let open Gen in
  let stride =
    frequency
      [
        (6, int_range (-3) 3);
        ( 1,
          ints_of
            [
              max_int;
              max_int / 2;
              (max_int / 2) + 1;
              max_numel;
              max_numel - 1;
              -(max_numel - 1);
              (max_numel / 2) + 1;
              max_int / 3;
              -(max_int / 2);
              -max_int;
              min_int;
            ] );
      ]
  in
  let shapes =
    frequency
      [
        (8, shape);
        (1, array ~size:(int_range 1 3) (int_range (-1) 3));
        ( 1,
          array ~size:(int_range 1 3)
            (ints_of
               [ 0; 1; 2; 1 lsl 26; 1 lsl 27; max_numel; max_numel + 1 ]) );
        (* No element, the other extents multiplying past max_numel. *)
        ( 1,
          of_list ~pp:pp_ints
            [
              [| 0; max_numel + 1 |];
              [| 1 lsl 27; 0; 1 lsl 27 |];
              [| max_numel; 2; 0 |];
            ] );
      ]
  in
  (* Non-negative strides and the offset that puts the last position at
     [max_numel - 1], so the span ends at [max_numel]: the draws below seldom
     do. *)
  let at_end =
    let* s = shape in
    let+ strides = array ~size:(const (Array.length s)) (int_range 0 3) in
    let reach = ref 0 in
    Array.iteri (fun i d -> reach := !reach + (max 0 (d - 1) * strides.(i))) s;
    (Iarray.of_array s, Iarray.of_array strides, max_numel - 1 - !reach)
  in
  let drawn =
    let* s = shapes in
    let* n = frequency [ (8, const (Array.length s)); (1, int_range 0 5) ] in
    let+ strides = array ~size:(const n) stride
    and+ least =
      frequency
        [
          (6, int_range (-2) 12);
          ( 1,
            ints_of
              [
                max_int;
                max_int - 1;
                min_int;
                max_int / 2;
                max_numel;
                max_numel - 1;
                max_numel - 2;
              ] );
        ]
    and+ lifted = bool in
    (* Raise the offset by the reach of the negative strides, where it fits, so
       that a negative stride often meets an offset that keeps positions
       non-negative. *)
    let offset =
      if lifted && n = Array.length s then
        let up =
          Array.fold_left add (Some least)
            (Array.map2
               (fun d t ->
                 if d > 1 && t < 0 && t <> min_int then
                   if fits d t then Some ((d - 1) * -t) else None
                 else Some 0)
               s strides)
        in
        Option.value up ~default:least
      else least
    in
    (Iarray.of_array s, Iarray.of_array strides, offset)
  in
  with_pp
    (fun ppf (s, st, o) ->
      Format.fprintf ppf "~offset:%d ~strides:%a %a" o pp_iints st pp_iints s)
    (frequency [ (19, drawn); (1, at_end) ])

let reasons =
  [
    "a negative extent";
    "too many elements";
    "strides of another length";
    "an axis' reach overflows";
    "a negative position";
    "a span past max_numel";
  ]

let law_v (s, strides, offset) =
  let expected = v_reference s strides offset in
  List.iter (fun r -> cover r (expected = Error r)) reasons;
  cover "no element, other extents past max_numel"
    (expected = Error "too many elements" && Iarray.mem 0 s);
  cover "a span that ends at max_numel"
    (match expected with
    | Ok _ -> numel s <> Some 0 && snd (L.span (L.v ~offset ~strides s)) = max_numel
    | Error _ -> false);
  let made = Result.is_ok expected in
  cover "a negative stride"
    (made && Iarray.exists2 (fun d t -> d > 1 && t < 0) s strides);
  cover "no element" (made && numel s = Some 0);
  match expected with
  | Error _ -> raises_match Exn.invalid_arg (fun () -> L.v ~offset ~strides s)
  | Ok (o, st) ->
      let l = L.v ~offset ~strides s in
      equal iints s (L.shape l);
      equal iints st (L.strides l);
      equal int o (L.offset l);
      equal int (Iarray.length s) (L.rank l);
      equal ~msg:"numel" (option int) (numel s) (Some (L.numel l));
      Iarray.iteri
        (fun i d ->
          equal ~msg:"dim" int d (L.dim l i);
          equal ~msg:"stride" int (Iarray.get st i) (L.stride l i))
        s

let law_contiguous s =
  let s = Iarray.of_array s in
  let l = L.contiguous s in
  let n = Option.get (numel s) in
  equal same s (L.shape l);
  equal (list int) (List.init n Fun.id) (positions l);
  satisfies ~claim:"canonical" layout canonical l

(* [refusal] is [None] of the shapes its interface states, which {!L.contiguous}
   takes, and the message {!L.contiguous} raises of any other. *)
let law_refusal (s, _, _) =
  let natural = Iarray.for_all (fun d -> d >= 0) s in
  let expected = Iarray.length s <= L.max_rank && natural && numel s <> None in
  cover "a layout's shape" expected;
  cover "a negative extent" (not natural);
  cover "too many elements" (natural && numel s = None);
  let why = L.refusal s in
  equal ~msg:"a layout's shape" bool expected (Option.is_none why);
  let raised =
    match L.contiguous s with
    | _ -> None
    | exception Invalid_argument m -> Some m
  in
  equal ~msg:"what contiguous raises" (option string)
    (Option.map (( ^ ) "Layout.contiguous: ") why)
    raised

(* [n] copies of [x]. *)
let make n x = Iarray.init n (Fun.const x)

let refusal_texts =
  let ones = String.concat "; " (List.init 33 (Fun.const "1")) in
  [
    ( ([| 2; -3 |] : int iarray),
      "shape [2; -3] has a negative extent at axis 1" );
    (make 33 1, "shape [" ^ ones ^ "] has 33 axes, more than 32");
    ( [| 1 lsl 27; 1 lsl 27 |],
      "shape [134217728; 134217728] has extents other than 0 that multiply \
       past 9007199254740992" );
  ]

let test_refusal_text (s, why) =
  equal (option string) (Some why) (L.refusal s)

(* The most axes and one more. *)
let refusal_examples =
  List.map (fun r -> (make r 1, make r 0, 0)) [ L.max_rank; L.max_rank + 1 ]

(* Calls a layout refuses, as data. *)
type call =
  | Contiguous of int array
  | V of { offset : int; strides : int array; shape : int array }
  | Bitcast of { from : int; into : int; layout : L.t }

let make_layout = function
  | Contiguous s -> Some (L.contiguous (Iarray.of_array s))
  | V { offset; strides; shape } ->
      Some
        (L.v ~offset ~strides:(Iarray.of_array strides) (Iarray.of_array shape))
  | Bitcast { from; into; layout } -> L.bitcast ~from ~into layout

let v ?(offset = 0) strides shape = V { offset; strides; shape }

(* Each row's call, and the axis its message names where one is at fault. *)
let refusals =
  let make n x = Array.make n x in
  [
    ("contiguous of too many axes", Contiguous (make 33 1), None);
    ("contiguous of a negative extent", Contiguous [| 2; -1 |], Some "axis 1");
    ("contiguous of too many elements", Contiguous [| max_int; 2 |], None);
    ("v of too many axes", v (make 33 0) (make 33 1), None);
    ("v of a negative extent", v [| 1; 1 |] [| 2; -1 |], Some "axis 1");
    ( "v of an axis whose reach overflows",
      v [| 1; (max_int / 2) + 1 |] [| 2; 3 |],
      Some "axis 1" );
    ("v of strides of another length", v [| 1 |] [| 2; 3 |], None);
    ("v of too many elements", v [| 0; 0 |] [| max_int; 2 |], None);
    ("contiguous past max_numel", Contiguous [| max_numel + 1 |], None);
    ( "contiguous of no element whose other extents pass max_numel",
      Contiguous [| 0; 1 lsl 27; (1 lsl 26) + 1 |],
      None );
    ( "contiguous of no element whose other extents overflow",
      Contiguous [| max_int; 2; 0 |],
      None );
    ( "a broadcast v past max_numel",
      v [| 0; 0 |] [| (max_numel / 2) + 1; 2 |],
      None );
    ( "v of no element whose other extents pass max_numel",
      v [| 0; 0; 0 |] [| max_numel; 2; 0 |],
      None );
    ("v of a negative position", v [| -1 |] [| 2 |], None);
    ("v whose span ends past max_numel", v [| max_numel |] [| 2 |], None);
    ("v whose offset is max_numel", v ~offset:max_numel [| 1 |] [| 1 |], None);
    ( "v whose negative reach passes max_numel",
      v ~offset:max_numel [| -max_numel |] [| 2 |],
      None );
    ( "bitcast to more elements than max_numel",
      Bitcast
        { from = 16; into = 8; layout = L.v ~strides:[| 0 |] [| max_numel |] },
      None );
  ]

(* The message of [f]'s Invalid_argument. *)
let refusal f =
  match f () with _ -> fail "no refusal" | exception Invalid_argument m -> m

let test_refuses (_, c, axis) =
  let m = refusal (fun () -> ignore (make_layout c)) in
  let prefix =
    match c with
    | Contiguous _ -> "Layout.contiguous:"
    | V _ -> "Layout.v:"
    | Bitcast _ -> "Layout.bitcast:"
  in
  starts_with ~prefix m;
  Option.iter (fun sub -> contains ~sub m) axis

let test_max_rank () =
  equal int 32 L.max_rank;
  equal int 32 (L.rank (L.contiguous (make 32 1)));
  equal int 32 (L.rank (L.v ~strides:(make 32 0) (make 32 2)))

(* Layouts whose extents, numel and span end reach max_numel. *)
let test_max_numel () =
  let reach = max_numel - 1 in
  equal int (1 lsl 53) max_numel;
  equal int max_numel (L.numel (L.contiguous [| max_numel |]));
  equal int max_numel (L.numel (L.v ~strides:[| 0; 0 |] [| max_numel / 2; 2 |]));
  equal (pair int int) (0, max_numel)
    (L.span (L.contiguous [| max_numel / 2; 2 |]));
  equal (pair int int) (0, max_numel)
    (L.span (L.v ~strides:[| reach |] [| 2 |]));
  equal (pair int int) (0, max_numel)
    (L.span (L.v ~offset:reach ~strides:[| -reach |] [| 2 |]));
  equal (pair int int) (reach, max_numel)
    (L.span (L.v ~offset:reach ~strides:[| 0 |] [| 1 |]))

(* A shape with no element takes other extents whose product is max_numel. *)
let test_no_element () =
  let s : int iarray = [| max_numel / 2; 2; 0 |] in
  equal iints s (L.shape (L.contiguous s));
  equal iints s (L.shape (L.v ~strides:[| 0; 0; 0 |] s));
  equal int 0 (L.numel (L.contiguous s))

let test_axis_refuses i =
  let l = L.contiguous [| 2; 3 |] in
  let axis = Printf.sprintf "axis %d" i in
  let dim = refusal (fun () -> L.dim l i) in
  starts_with ~prefix:"Layout.dim:" dim;
  contains ~sub:axis dim;
  let stride = refusal (fun () -> L.stride l i) in
  starts_with ~prefix:"Layout.stride:" stride;
  contains ~sub:axis stride

(* The words [f] allocates over a thousand calls, beyond the loop's own. *)
let words f =
  let count g =
    let before = Gc.minor_words () in
    for _ = 1 to 1000 do
      ignore (Sys.opaque_identity (g ()))
    done;
    Gc.minor_words () -. before
  in
  count f -. count (fun () -> 0)

let test_no_allocation () =
  let l = L.contiguous [| 2; 3; 4; 5 |] in
  let l' = L.v ~offset:1 ~strides:[| 60; 20; 5; 1 |] [| 2; 3; 4; 5 |] in
  let zero = float 0.5 in
  let s : int iarray = [| 2; 3; 4; 5 |] in
  equal ~msg:"refusal" zero 0.
    (words (fun () -> Bool.to_int (Option.is_none (L.refusal s))));
  equal ~msg:"rank" zero 0. (words (fun () -> L.rank l));
  equal ~msg:"dim" zero 0. (words (fun () -> L.dim l 2));
  equal ~msg:"stride" zero 0. (words (fun () -> L.stride l 2));
  equal ~msg:"offset" zero 0. (words (fun () -> L.offset l));
  equal ~msg:"numel" zero 0. (words (fun () -> L.numel l));
  equal ~msg:"shape" zero 0. (words (fun () -> L.shape l));
  equal ~msg:"strides" zero 0. (words (fun () -> L.strides l));
  equal ~msg:"is_contiguous" zero 0.
    (words (fun () -> Bool.to_int (L.is_contiguous l)));
  equal ~msg:"is_distinct" zero 0.
    (words (fun () -> Bool.to_int (L.is_distinct l)));
  equal ~msg:"equal" zero 0. (words (fun () -> Bool.to_int (L.equal l l')));
  equal ~msg:"hash" zero 0. (words (fun () -> L.hash l))

(* Movements *)

(* One view of each constructor, a movement Move.shape refuses, and a reshape
   no strides express: every outcome, on every run. *)
let move_examples =
  let l = L.contiguous [| 2; 3 |] in
  let r start count step = { M.start; count; step } in
  [
    (l, M.Reshape [| 3; 2 |]);
    (l, M.Broadcast [| 4; 2; 3 |]);
    (l, M.Permute [| 1; 0 |]);
    (l, M.Slice [| r 1 1 1; r 2 2 (-2) |]);
    (l, M.Window [| { M.axis = 1; size = 2; step = 1; dilation = 1 } |]);
    (l, M.Permute [| 0; 0 |]);
    (L.v ~strides:[| 1; 3 |] [| 3; 2 |], M.Reshape [| 6 |]);
  ]

let law_move (l, m) =
  let s = L.shape l in
  match M.shape m s with
  | exception Invalid_argument _ ->
      collect "refused";
      raises_match Exn.invalid_arg (fun () -> L.move m l)
  | s' -> (
      let s = Iarray.to_array s in
      let target idx = position l (source m s idx) in
      match L.move m l with
      | Some l' ->
          collect
            (match m with
            | M.Reshape _ -> "a reshape view"
            | M.Broadcast _ -> "broadcast"
            | M.Permute _ -> "permute"
            | M.Slice _ -> "slice"
            | M.Window _ -> "window");
          equal iints s' (L.shape l');
          List.iter
            (fun idx ->
              equal
                ~msg:(Format.asprintf "%a" pp_ints idx)
                int (target idx) (position l' idx))
            (indices (Iarray.to_array s'))
      | None ->
          collect "a reshape no strides express";
          (match m with
          | M.Reshape _ -> ()
          | _ -> failf "%a answered None" pp_move m);
          satisfies ~claim:"no strides express the reshape" iints
            (fun s' -> not (expressible (Iarray.to_array s') target))
            s')

(* Bitcasts *)

(* Two widths and a layout of elements of the first, often the narrowing of a
   layout of the second, so that widening has its last axis. *)
let bitcast_case =
  let open Gen in
  with_pp
    (fun ppf (from, into, l) ->
      Format.fprintf ppf "%d bits to %d, %a" from into L.pp l)
    (let width = of_list ~pp:Format.pp_print_int [ 4; 8; 16; 32 ] in
     let* from = width in
     let* into = width in
     let* l = any_layout in
     let+ narrowed = bool in
     let r = into / from in
     let l =
       if narrowed && r > 1 && L.rank l < L.max_rank then
         L.v
           ~offset:(L.offset l * r)
           ~strides:(Iarray.append (Iarray.map (( * ) r) (L.strides l)) [| 1 |])
           (Iarray.append (L.shape l) [| r |])
       else l
     in
     (from, into, l))

(* [r] elements of the narrower width make one of the wider, in order from a
   position that is a multiple of [r]. *)
let law_bitcast (from, into, l) =
  let r = max from into / min from into in
  let s = Iarray.to_array (L.shape l) in
  let k = Array.length s in
  (* Whether the elements at [wide]'s indices [s] are those [narrow] has along
     its last axis. *)
  let parts narrow s wide =
    List.for_all
      (fun idx ->
        List.for_all
          (fun j ->
            position narrow (Array.append idx [| j |]) = (wide idx * r) + j)
          (List.init r Fun.id))
      (indices s)
  in
  let refused =
    if from > into then k = L.max_rank
    else from < into && (k = 0 || s.(k - 1) <> r)
  in
  cover "one width" (from = into);
  cover "narrowing" (from > into && not refused);
  cover "another last axis" (from < into && refused);
  if refused then
    raises_match Exn.invalid_arg (fun () -> L.bitcast ~from ~into l)
  else
    let cast = L.bitcast ~from ~into l in
    cover "widening" (from < into && Option.is_some cast);
    cover "no layout" (Option.is_none cast);
    Option.iter (satisfies ~claim:"canonical" layout canonical) cast;
    if from = into then equal (option layout) (Some l) cast
    else if from > into then begin
      let l' = require_some cast in
      equal iints (Iarray.append (L.shape l) [| r |]) (L.shape l');
      satisfies ~claim:"l's elements in parts" layout
        (fun l' -> parts l' s (position l))
        l'
    end
    else
      let outer = Array.sub s 0 (k - 1) in
      match cast with
      | Some l' ->
          equal iints (Iarray.of_array outer) (L.shape l');
          satisfies ~claim:"l's elements joined" layout
            (fun l' -> parts l outer (position l'))
            l'
      | None ->
          satisfies ~claim:"elements that make no wider one" layout
            (fun l ->
              not
                (parts l outer (fun idx ->
                     position l (Array.append idx [| 0 |]) / r)))
            l

(* Axis maps *)

(* A layout of [any_layout] and an axis map of its shape, in order where
   [ordered]. *)
let layout_and_map ~ordered =
  let open Gen in
  with_pp
    (fun ppf (l, m) -> Format.fprintf ppf "%a, %a" L.pp l pp_move m)
    (let* l = any_layout in
     let+ m = axis_map_of ~ordered (Iarray.to_array (L.shape l)) in
     (l, m))

let entries = function
  | M.Permute p -> Iarray.to_array p
  | M.Reshape _ | Broadcast _ | Slice _ | Window _ -> invalid_arg "entries"

(* An axis map is a view, and one that keeps its axes in order reaches each
   index's position as the reshape to its shape does. *)
let law_map_reshape (l, m) =
  let p = entries m in
  let listed = List.filter (fun a -> a >= 0) (Array.to_list p) in
  cover "an axis of one element left out" (List.length listed < L.rank l);
  cover "a new axis" (Array.mem (-1) p);
  let s = Iarray.to_array (L.shape l) in
  let s' = M.shape m (L.shape l) in
  match L.move m l with
  | None -> fail "an axis map answered None"
  | Some l' ->
      List.iter
        (fun idx ->
          equal
            ~msg:(Format.asprintf "%a" pp_ints idx)
            int
            (position l (source (M.Reshape s') s idx))
            (position l' idx))
        (indices (Iarray.to_array s'))

(* The map that undoes [p] over [r] axes: each axis [p] lists at its place,
   each it leaves out a new axis, each it adds left out. *)
let undo r p =
  Array.init r (fun a ->
      match Array.find_index (( = ) a) p with Some i -> i | None -> -1)

(* Removing the axes a map adds and adding back those it removes gives the
   layout back: squeeze undoes unsqueeze, and unsqueeze squeeze. *)
let law_map_undone (l, m) =
  let back = M.Permute (Iarray.of_array (undo (L.rank l) (entries m))) in
  Law.round_trip layout layout
    (fun l -> require_some (L.move m l))
    (fun l' -> require_some (L.move back l'))
    l

let maps_composed =
  let open Gen in
  with_pp
    (fun ppf (l, m, m') ->
      Format.fprintf ppf "%a, %a then %a" L.pp l pp_move m pp_move m')
    (let* l = any_layout in
     let* m = axis_map_of (Iarray.to_array (L.shape l)) in
     let s' = M.shape m (L.shape l) in
     let+ m' = axis_map_of (Iarray.to_array s') in
     (l, m, m'))

(* Two maps in turn are the map that composes them: axis [i] of the second
   names axis [q.(i)] of the first's result, which names the argument's
   [p.(q.(i))]. *)
let law_map_composed (l, m, m') =
  let p = entries m and q = entries m' in
  let pq = Array.map (fun i -> if i < 0 then -1 else p.(i)) q in
  let twice = Option.get (L.move m' (Option.get (L.move m l))) in
  equal layout (Option.get (L.move (M.Permute (Iarray.of_array pq)) l)) twice

(* Canonical form *)

let law_canonical_move (l, m) =
  let moved = try L.move m l with Invalid_argument _ -> None in
  let viewed p = match moved with Some l' -> p l' | None -> false in
  cover "an extent-1 axis" (viewed (fun l' -> Iarray.mem 1 (L.shape l')));
  cover "no element" (viewed (fun l' -> L.numel l' = 0));
  match moved with
  | None -> ()
  | Some l' -> if not (canonical l') then failf "%a is not canonical" L.pp l'

(* Two layouts of one shape over strides in [-1, 1], so that many map indices
   alike. *)
let similar =
  let open Gen in
  with_pp
    (fun ppf (a, b) -> Format.fprintf ppf "%a, %a" L.pp a L.pp b)
    (let* s = shape in
     let r = const (Array.length s) in
     let layout =
       let+ strides = array ~size:r (int_range (-1) 1)
       and+ least = int_range 2 3 in
       L.v ~offset:(lift s strides least) ~strides:(Iarray.of_array strides)
         (Iarray.of_array s)
     in
     pair layout layout)

let law_equal (a, b) =
  let same = positions a = positions b in
  cover "the same map" same;
  cover "different maps" (not same);
  let claim = if same then "equal: one map" else "not equal: different maps" in
  satisfies ~claim (pair layout layout) (fun (a, b) -> L.equal a b = same) (a, b)

let law_equivalence pair = Law.equivalence layout pair

let law_hash (a, b) =
  cover "equal" (L.equal a b);
  if L.equal a b then equal int (L.hash a) (L.hash b)

(* [v] on [l]'s own fields, with every extent-1 stride respelled. *)
let respell l =
  let s = L.shape l in
  let strides =
    Iarray.mapi (fun i t -> if Iarray.get s i = 1 then 7 else t) (L.strides l)
  in
  L.v ~offset:(L.offset l) ~strides s

let law_respelled l =
  equal layout l (respell l);
  equal int (L.hash l) (L.hash (respell l))

let other_shapes =
  [
    ("[1] and []", ([| 1 |], [||]));
    ("[0; 2] and [2; 0]", ([| 0; 2 |], [| 2; 0 |]));
  ]

let test_other_shapes (_, (s, s')) =
  satisfies ~claim:"not equal" (pair layout layout)
    (fun (a, b) -> not (L.equal a b))
    (L.contiguous (Iarray.of_array s), L.contiguous (Iarray.of_array s'))

(* Flags and span *)

let law_contiguous_flag l =
  let ps = positions l in
  let c_order = List.mapi (fun k _ -> L.offset l + k) ps in
  cover "contiguous" (ps = c_order && ps <> []);
  cover "not contiguous" (ps <> c_order);
  let claim = if ps = c_order then "contiguous" else "not contiguous" in
  satisfies ~claim layout (fun l -> L.is_contiguous l = (ps = c_order)) l

(* The distinct test: axes of extent above 1 ordered by [|stride|], ties by
   axis, each stride past the reach of the axes before it. A layout with no
   element reaches no position twice, whatever its strides. *)
let distinct_rule l =
  let axes =
    List.filter (fun i -> L.dim l i > 1) (List.init (L.rank l) Fun.id)
  in
  let key i = (abs (L.stride l i), i) in
  let axes = List.sort (fun i j -> compare (key i) (key j)) axes in
  let rec go reach = function
    | [] -> true
    | i :: rest ->
        abs (L.stride l i) > reach
        && go (reach + ((L.dim l i - 1) * abs (L.stride l i))) rest
  in
  L.numel l = 0 || go 0 axes

let law_distinct_rule l =
  cover "distinct" (L.is_distinct l);
  cover "not distinct" (not (L.is_distinct l));
  cover "no element" (L.numel l = 0);
  satisfies ~claim:"is_distinct iff the stated rule holds" layout
    (fun l -> L.is_distinct l = distinct_rule l)
    l

let law_distinct_sound l =
  cover "distinct" (L.is_distinct l);
  cover "a repeated position" (not (distinct (positions l)));
  if L.is_distinct l then
    satisfies ~claim:"no position twice" (list int) distinct (positions l)

(* Views that keep positions apart: 2 times in 3 any, 1 time in 3 a strided
   view of two elements or more, a slice by -1 or ±2 of an axis of 3 or 4
   elements, then up to two more such views. About a third of the cases
   are then strided views, so that 100 cases cover them but with
   probability below 10^-15. *)
let apart_views =
  let open Gen in
  let strided =
    let* s = array ~size:(int_range 1 4) (int_range 1 4) in
    let* a = int_range 0 (Array.length s - 1) in
    let* d = int_range 3 4 in
    let* step = ints_of [ -2; -1; 2 ] in
    let s = Array.mapi (fun i v -> if i = a then d else v) s in
    let start = if step > 0 then 0 else d - 1 in
    let cut i v =
      if i = a then { M.start; count = ((d - 1) / abs step) + 1; step }
      else { M.start = 0; count = v; step = 1 }
    in
    let slice = M.Slice (Iarray.of_array (Array.mapi cut s)) in
    let l = L.contiguous (Iarray.of_array s) in
    moved_by ~apart:true 2 (Option.get (L.move slice l))
  in
  Gen.with_pp L.pp (frequency [ (2, reached ~apart:true); (1, strided) ])

let law_distinct_views l =
  cover "a strided view" ((not (L.is_contiguous l)) && L.numel l > 1);
  satisfies ~claim:"distinct" layout L.is_distinct l

(* A scalar broadcast to two elements, a counterexample of ddc0b13c01's, whose
   layout was kept C-contiguous. *)
let scalar_broadcast =
  Option.get (L.move (M.Broadcast [| 2 |]) (L.contiguous [||]))

(* A layout of [reached], or the scalar where it has no element, and a movement
   that repeats a position: a new axis of two or three elements, or windows of
   step 1 and a size from 2 to one below an axis of three elements or more, so
   that two windows overlap. *)
let repeating =
  let open Gen in
  let* l = reached ~apart:false in
  let l = if L.numel l = 0 then L.contiguous [||] else l in
  let s = Iarray.to_array (L.shape l) in
  let* broadcast = bool in
  let+ m =
    match Array.find_index (fun d -> d >= 3) s with
    | Some axis when not broadcast ->
        let+ size = int_range 2 (s.(axis) - 1) in
        M.Window [| { M.axis; size; step = 1; dilation = 1 } |]
    | _ ->
        let+ k = int_range 2 3 in
        M.Broadcast (Iarray.of_array (Array.append [| k |] s))
  in
  (m, Option.get (L.move m l))

let repeating =
  Gen.with_pp
    (fun ppf (m, l) -> Format.fprintf ppf "%a: %a" pp_move m L.pp l)
    repeating

(* Two windows of two elements over three. *)
let overlapping =
  let m = M.Window [| { M.axis = 0; size = 2; step = 1; dilation = 1 } |] in
  (m, Option.get (L.move m (L.contiguous [| 3 |])))

let law_repeats (m, l) =
  cover "a broadcast" (match m with M.Broadcast _ -> true | _ -> false);
  cover "an overlapping window" (match m with M.Window _ -> true | _ -> false);
  satisfies ~claim:"not distinct" layout (fun l -> not (L.is_distinct l)) l

let law_span l =
  let lo, hi = L.span l in
  at_least ~msg:"lo" int ~than:0 lo;
  match positions l with
  | [] -> equal (pair int int) (0, 0) (lo, hi)
  | ps ->
      List.iter
        (fun p -> if p < lo || p >= hi then failf "%d outside [%d, %d)" p lo hi)
        ps

(* Every layout the constructors and movements make is well formed: strides
   of its shape's length, at most max_rank axes, a position no lower than
   0. The doors read layouts without checking this again. *)
let law_well_formed l =
  equal ~msg:"strides" int (L.rank l) (Iarray.length (L.strides l));
  at_most ~msg:"rank" int ~than:L.max_rank (L.rank l);
  at_least ~msg:"offset" int ~than:0 (L.offset l)

(* Coalescing *)

let same_shape =
  let open Gen in
  with_pp
    (fun ppf ls -> Format.pp_print_list L.pp ppf ls)
    (let* l = one_of [ strided; reached ~apart:false ] in
     let s = L.shape l in
     let other =
       one_of [ strided_of (Iarray.to_array s); constant (L.contiguous s) ]
     in
     let+ others = list ~size:(int_range 0 3) other in
     l :: others)

(* Whether axes [i] and [i + 1] of [l] lie as one run. *)
let one_run l i = L.stride l i = L.dim l (i + 1) * L.stride l (i + 1)

(* [coalesce ls] checked against what its interface states: the layouts it
   answers, of one shape. *)
let coalesced ls =
  let cs = L.coalesce (Array.of_list ls) in
  let s = L.shape cs.(0) in
  equal ~msg:"layouts" int (List.length ls) (Array.length cs);
  at_least ~msg:"rank" int ~than:1 (Iarray.length s);
  Array.iter (fun c -> equal ~msg:"one shape" iints s (L.shape c)) cs;
  if Iarray.length s > 1 && Iarray.mem 1 s then
    failf "the extent-1 axis of %a is kept" pp_iints s;
  for i = 0 to Iarray.length s - 2 do
    if Array.for_all (fun c -> one_run c i) cs then
      failf "axes %d and %d of %a lie as one run" i (i + 1) pp_iints s
  done;
  List.iteri (fun k l -> equal (list int) (positions l) (positions cs.(k))) ls;
  cs

let law_coalesce ls =
  let cs = coalesced ls in
  let rank = List.fold_left (fun r l -> max r (L.rank l)) 1 ls in
  cover "merges axes" (L.rank cs.(0) < rank)

(* Any number of layouts, one below the door's runs to many past them,
   merge where every one lays two axes out as one run: contiguous ones
   into one axis, and with a transposed one last, none. *)
let test_coalesce_counts () =
  let a = L.contiguous [| 2; 3 |] and t = L.v ~strides:[| 1; 2 |] [| 2; 3 |] in
  let layouts n last = List.init n (fun k -> if k = n - 1 then last else a) in
  List.iter
    (fun n ->
      let msg = Printf.sprintf "%d layouts" n in
      equal ~msg int 1 (L.rank (coalesced (layouts n a)).(0));
      if n > 1 then equal ~msg int 2 (L.rank (coalesced (layouts n t)).(0)))
    [ 1; 2; 17; 18; 19; 32; 100 ];
  starts_with ~prefix:"Layout.coalesce:" (refusal (fun () -> L.coalesce [||]));
  starts_with ~prefix:"Layout.coalesce:"
    (refusal (fun () -> L.coalesce [| a; L.contiguous [| 3; 2 |] |]))

let test_pp () =
  let l = L.v ~offset:17 ~strides:[| 23; 19 |] [| 7; 5 |] in
  in_order ~subs:[ "7"; "5"; "23"; "19"; "17" ] (Format.asprintf "%a" L.pp l)

let tests =
  [
    group "max_rank and max_numel"
      [
        test "max_rank is 32, and contiguous and v reach it" test_max_rank;
        test "max_numel is 2^53, and extents, numel and spans reach it"
          test_max_numel;
        test "a shape with no element takes other extents up to max_numel"
          test_no_element;
      ];
    prop ~count:1000 ~examples:refusal_examples
      "refusal is None of a layout's shapes, and why contiguous raises of \
       others"
      v_args law_refusal;
    cases "refusal prints the shape and what is wrong with it" ~id:snd
      refusal_texts test_refusal_text;
    prop
      "contiguous s places element k at position k in canonical form, and its \
       shape is s itself"
      shape law_contiguous;
    group "v"
      [
        prop ~count:1000
          "keeps its arguments in canonical form, and raises iff they do not \
           fit"
          v_args law_v;
        cases
          "refuses each stated case, naming itself and the axis at fault where \
           one is"
          ~id:(fun (n, _, _) -> n)
          refusals test_refuses;
      ];
    group "queries"
      [
        cases "dim and stride refuse an axis out of range, naming it"
          ~id:string_of_int
          [ -1; 2; min_int; max_int ]
          test_axis_refuses;
        test
          "refusal of a layout's shape, queries, flags, equal and hash \
           allocate nothing"
          test_no_allocation;
      ];
    group "span"
      [
        prop "holds every position, from 0 up" any_layout law_span;
        prop "every layout made is well formed" any_layout law_well_formed;
      ];
    prop
      ~examples:[ scalar_broadcast; L.contiguous [| 0; 3 |] ]
      "is_contiguous iff C order is offset + k" any_layout law_contiguous_flag;
    group "is_distinct"
      [
        prop ~count:200 "is the test its interface states" any_layout
          law_distinct_rule;
        prop ~count:200 "is never true of a repeated position" any_layout
          law_distinct_sound;
        prop "holds of views that keep positions apart" apart_views
          law_distinct_views;
        prop
          ~examples:[ (M.Broadcast [| 2 |], scalar_broadcast); overlapping ]
          "is false of every broadcast and overlapping window" repeating
          law_repeats;
      ];
    group "move"
      [
        prop ~count:500 ~examples:move_examples
          "a movement is its index map, None is a reshape no strides express, \
           and it raises as Move.shape does"
          layout_and_move law_move;
        prop "a movement's layout is canonical" layout_and_move
          law_canonical_move;
        prop ~count:200
          "an axis map in order reaches what the reshape to its shape does"
          (layout_and_map ~ordered:true) law_map_reshape;
        prop "a map's undoing gives the layout back"
          (layout_and_map ~ordered:false) law_map_undone;
        prop "two maps in turn are their composition" maps_composed
          law_map_composed;
      ];
    prop ~count:1000
      "bitcast's elements hold l's bits in order, None is parts no wider \
       element holds, and it raises on another last axis and past max_rank"
      bitcast_case law_bitcast;
    group "coalesce"
      [
        prop
          "merges every run, drops extent-1 axes and keeps each layout's \
           positions in order"
          same_shape law_coalesce;
        test "takes any number of layouts of one shape" test_coalesce_counts;
      ];
    group "equal"
      [
        prop "layouts of one shape are equal iff they map indices alike" similar
          law_equal;
        prop "is an equivalence" similar law_equivalence;
        cases "layouts of other shapes differ" ~id:fst other_shapes
          test_other_shapes;
        prop
          "v of a layout's fields is the layout, whatever its extent-1 strides"
          any_layout law_respelled;
      ];
    prop "equal layouts hash alike" similar law_hash;
    test "pp shows shape, strides and offset" test_pp;
  ]

let () = exit (run "nx_array.layout" tests)
