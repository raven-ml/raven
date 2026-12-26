(* Tests of Tolk.Indexing: which nodes are gathers, each movement as index
   arithmetic, and the selection of a lane. *)

open Windtrap
open Tolk

let z n = `Int (Bigint.of_int n)
let size shape = List.fold_left ( * ) 1 shape
let ints = List.map (fun n -> Ops.Int n)

let range ?(axis_type = Ops.Axis_type.Weak) n axis =
  Ops.range ~axis_type n [ axis ]

let ranges shape = List.mapi (fun axis n -> range (Int n) axis) shape
let cpu = "CPU"
let p slot shape = Shape.param ~device:cpu ~shape:(ints shape) slot Float32

(* [index slot n] is a value of [n] integers, the storage of [slot] read as
   indices. *)
let index slot n =
  Ops.cast (Shape.param ~device:cpu ~shape:[ Int n ] slot Int32) Weak_int

(* is_gather *)

let gather u = satisfies ~claim:"a gather" Uops.uop Indexing.is_gather (u ())

let not_gather u =
  satisfies ~claim:"not a gather" Uops.uop
    (fun u -> not (Indexing.is_gather u))
    (u ())

let is_gather =
  group "is_gather"
    [
      cases "an index of a tensor by a value with axes is a gather" ~id:fst
        [
          ( "by a value of one axis",
            fun () -> Ops.index (p 1 [ 4; 3 ]) [ index 2 5 ] );
          ( "by a value of two axes",
            fun () ->
              Ops.index (p 1 [ 4 ])
                [ Shape.reshape (index 2 6) (ints [ 2; 3 ]) ] );
        ]
        (fun (_, u) -> gather u);
      cases "an index by scalars is not a gather" ~id:fst
        [
          ("by a constant", fun () -> Ops.index (p 1 [ 4; 3 ]) [ Ops.int 1 ]);
          ("by a range", fun () -> Ops.index (p 1 [ 4 ]) [ range (Int 4) 0 ]);
          ( "by a variable",
            fun () -> Ops.index (p 1 [ 4 ]) [ Ops.variable "i" (z 0) (z 3) ] );
        ]
        (fun (_, u) -> not_gather u);
      cases "a node other than an index is not a gather" ~id:fst
        [
          ("storage", fun () -> p 1 [ 4 ]);
          ("a movement", fun () -> Shape.reshape (p 1 [ 4 ]) (ints [ 2; 2 ]));
        ]
        (fun (_, u) -> not_gather u);
    ]

(* apply_movement_op *)

let n () = Ops.variable "n" (z 1) (z 8)

let moved file f =
  Golden.graph file (fun () ->
      let in_shape, m, idxs = f () in
      Ops.sink (Indexing.apply_movement_op in_shape m idxs))

let movement_goldens =
  group "indexes each movement as its golden states"
    [
      moved "movement_shrink.golden" (fun () ->
          ( ints [ 8; 6 ],
            Ops.Shrink [ (Int 2, Int 4); (Int 0, Int 6) ],
            ranges [ 4; 6 ] ));
      moved "movement_permute.golden" (fun () ->
          (ints [ 2; 3; 4 ], Ops.Permute [ 2; 0; 1 ], ranges [ 4; 2; 3 ]));
      moved "movement_expand.golden" (fun () ->
          (ints [ 3 ], Ops.Expand (ints [ 2; 4 ]), ranges [ 2; 4; 3 ]));
      moved "movement_expand_symbolic.golden" (fun () ->
          let n = n () in
          ( ints [ 3 ],
            Ops.Expand [ Sym n ],
            [ range (Sym n) 0; range (Int 3) 1 ] ));
      moved "movement_pad.golden" (fun () ->
          ( ints [ 4; 4 ],
            Ops.Pad [ (Int 1, Int 7); (Int 0, Int 4) ],
            ranges [ 7; 4 ] ));
      moved "movement_pad_end.golden" (fun () ->
          ( ints [ 4; 4 ],
            Ops.Pad [ (Int 0, Int 6); (Int 0, Int 4) ],
            ranges [ 6; 4 ] ));
      moved "movement_pad_symbolic.golden" (fun () ->
          let n_plus_2 = Ops.O.(n () + int 2) in
          ( [ Sym (n ()); Int 4 ],
            Ops.Pad [ (Int 1, Sym n_plus_2); (Int 0, Int 4) ],
            [ range (Sym n_plus_2) 0; range (Int 4) 1 ] ));
      moved "movement_reshape_flatten.golden" (fun () ->
          (ints [ 2; 3 ], Ops.Reshape (ints [ 6 ]), ranges [ 6 ]));
      moved "movement_reshape_unflatten.golden" (fun () ->
          (ints [ 6 ], Ops.Reshape (ints [ 2; 3 ]), ranges [ 2; 3 ]));
      moved "movement_reshape_regroup.golden" (fun () ->
          (ints [ 4; 6 ], Ops.Reshape (ints [ 3; 8 ]), ranges [ 3; 8 ]));
      moved "movement_reshape_unit_axes.golden" (fun () ->
          (ints [ 1; 4; 1 ], Ops.Reshape (ints [ 4 ]), ranges [ 4 ]));
      moved "movement_reshape_symbolic.golden" (fun () ->
          let n4 = Ops.O.(n () * int 4) in
          ([ Sym (n ()); Int 4 ], Ops.Reshape [ Sym n4 ], [ range (Sym n4) 0 ]));
      moved "movement_reshape_of_flipped.golden" (fun () ->
          ( ints [ 12 ],
            Ops.Reshape (ints [ 3; 4 ]),
            [ Ops.O.(int 2 - range (Int 3) 0); range (Int 4) 1 ] ));
      moved "movement_reshape_of_padded.golden" (fun () ->
          let r0 = range (Int 3) 0 in
          ( ints [ 8 ],
            Ops.Reshape (ints [ 2; 4 ]),
            [
              Shape.valid Ops.O.(r0 - int 1) Ops.O.(r0 >= int 1);
              range (Int 4) 1;
            ] ));
    ]

(* The index law of a movement: the source, stored row-major, read at the index
   that apply_movement_op gives for an element of the result, is that element of
   the moved source as the movement defines it (Tensors), and an element that a
   pad adds is one whose index is invalid. The source's element [j] holds [j +
   1], so that a padded [0] is told from a read.

   The composition law: the index of two movements of one kind, applied in turn,
   reads what the index of the one movement they make reads. *)

let concrete u =
  List.map
    (function Ops.Int n -> n | Sym _ -> invalid_arg "a symbolic shape")
    (Shape.shape u)

let source in_shape = Shape.param ~shape:[ Int (size in_shape) ] 0 Int32
let elements in_shape = Array.init (size in_shape) (fun j -> z (j + 1))
let view in_shape = Shape.reshape (source in_shape) (ints in_shape)
let shape_of in_shape m = concrete (Shape.mop (view in_shape) m)

(* The source read at [idxs] over the ranges [rs] of the result. *)
let reads in_shape rs idxs =
  let offset =
    List.fold_left2
      (fun acc n i -> Ops.O.((acc * int n) + i))
      (Ops.int 0) in_shape idxs
  in
  let read = Ops.index (source in_shape) [ offset ] in
  Interpreter.eval_over ~buffers:[ (0, elements in_shape) ] rs read

(* [moved in_shape m] is the elements of the movement [m] of the source. The
   source holds no zero, so a zero is an element a pad adds, which a read at an
   invalid index gives. *)
let moved in_shape m =
  let moved = Shape.mop (view in_shape) m in
  Array.to_list (Tensors.eval ~buffers:[ (0, elements in_shape) ] moved)

let apply in_shape m idxs = Indexing.apply_movement_op (ints in_shape) m idxs

let index_law (in_shape, m) =
  let out_shape = shape_of in_shape m in
  cover "an empty axis" (List.mem 0 in_shape || List.mem 0 out_shape);
  cover "an element is read" (not (List.mem 0 out_shape));
  let rs = ranges out_shape in
  equal (list Dtypes.const) (moved in_shape m)
    (reads in_shape rs (apply in_shape m rs))

(* A pad's law says something only where the pad adds elements. *)
let pad_law (in_shape, m) =
  cover "an element is padded" (List.mem (`Int Bigint.zero) (moved in_shape m));
  index_law (in_shape, m)

let composite (m1 : Ops.movement) (m2 : Ops.movement) : Ops.movement =
  let int = function Ops.Int n -> n | Sym _ -> invalid_arg "symbolic" in
  match (m1, m2) with
  | Reshape _, Reshape s -> Reshape s
  | Expand a1, Expand a2 -> Expand (a2 @ a1)
  | Pad p1, Pad p2 ->
      Pad
        (List.map2
           (fun (b1, _) (b2, s) -> (Ops.Int (int b1 + int b2), s))
           p1 p2)
  | Shrink b1, Shrink b2 ->
      Shrink
        (List.map2
           (fun (s1, _) (s2, n) -> (Ops.Int (int s1 + int s2), n))
           b1 b2)
  | Permute p1, Permute p2 -> Permute (List.map (List.nth p1) p2)
  | _ -> invalid_arg "movements of two kinds"

let composition_law (in_shape, m1, m2) =
  let mid = shape_of in_shape m1 in
  let out_shape = shape_of mid m2 in
  cover "an empty axis" (List.mem 0 in_shape || List.mem 0 out_shape);
  cover "an element is read" (not (List.mem 0 out_shape));
  let rs = ranges out_shape in
  equal (list Dtypes.const)
    (reads in_shape rs (apply in_shape (composite m1 m2) rs))
    (reads in_shape rs (apply in_shape m1 (apply mid m2 rs)))

(* Generators: shapes of up to three axes of up to four elements, an axis empty
   one time in seven, and a movement of each kind that fits a shape. *)

let pp_sint ppf = function
  | Ops.Int n -> Format.pp_print_int ppf n
  | Sym u -> Format.pp_print_string ppf (Render.render u)

let pp_list pp ppf l =
  Format.fprintf ppf "[%a]"
    (Format.pp_print_list ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ") pp)
    l

let pp_movement ppf (m : Ops.movement) =
  let pp_pair ppf (a, b) = Format.fprintf ppf "(%a, %a)" pp_sint a pp_sint b in
  match m with
  | Reshape s -> Format.fprintf ppf "Reshape %a" (pp_list pp_sint) s
  | Expand s -> Format.fprintf ppf "Expand %a" (pp_list pp_sint) s
  | Pad p -> Format.fprintf ppf "Pad %a" (pp_list pp_pair) p
  | Shrink b -> Format.fprintf ppf "Shrink %a" (pp_list pp_pair) b
  | Permute o -> Format.fprintf ppf "Permute %a" (pp_list Format.pp_print_int) o

let rec each = function
  | [] -> Gen.constant []
  | g :: gs -> Gen.map (fun (x, xs) -> x :: xs) (Gen.pair g (each gs))

let axis = Gen.frequency [ (1, Gen.constant 0); (6, Gen.int_range 1 4) ]
let shape = Gen.list ~size:(Gen.int_range 1 3) axis
let divisors n = List.filter (fun d -> n mod d = 0) (List.init n succ)

(* [factors k n] draws [k] axes of [n] elements in all; of none, at least one
   axis is empty. *)
let rec factors k n =
  let open Gen in
  if k = 1 then constant [ n ]
  else if n = 0 then
    let* d = axis in
    let+ rest = factors (k - 1) (if d = 0 then 1 else 0) in
    d :: rest
  else
    let* d = of_list (divisors n) in
    let+ rest = factors (k - 1) (n / d) in
    d :: rest

let movement kind in_shape : Ops.movement Gen.t =
  let open Gen in
  let per_axis f = each (List.map f in_shape) in
  match kind with
  | `Reshape ->
      let* k = int_range 1 3 in
      let+ s = factors k (size in_shape) in
      Ops.Reshape (ints s)
  | `Expand ->
      let+ added = list ~size:(int_range 0 2) (int_range 1 3) in
      Ops.Expand (ints added)
  | `Pad ->
      let+ p =
        per_axis (fun n ->
            let+ before = int_range 0 2 and+ after = int_range 0 2 in
            (Ops.Int before, Ops.Int (n + before + after)))
      in
      Ops.Pad p
  | `Shrink ->
      let empty n =
        let+ start = int_range 0 n in
        (Ops.Int start, Ops.Int 0)
      in
      let nonempty n =
        let* start = int_range 0 (n - 1) in
        let+ length = int_range 1 (n - start) in
        (Ops.Int start, Ops.Int length)
      in
      let+ b =
        per_axis (fun n ->
            if n = 0 then empty n
            else frequency [ (1, empty n); (6, nonempty n) ])
      in
      Ops.Shrink b
  | `Permute ->
      let+ o = permutation (List.init (List.length in_shape) Fun.id) in
      Ops.Permute o

let one kind =
  Gen.(
    let* s = shape in
    let+ m = movement kind s in
    (s, m))
  |> Gen.with_pp (fun ppf (s, m) ->
      Format.fprintf ppf "%a of %a" pp_movement m
        (pp_list Format.pp_print_int)
        s)

let two kind =
  Gen.(
    let* s = shape in
    let* m1 = movement kind s in
    let+ m2 = movement kind (shape_of s m1) in
    (s, m1, m2))
  |> Gen.with_pp (fun ppf (s, m1, m2) ->
      Format.fprintf ppf "%a of %a of %a" pp_movement m2 pp_movement m1
        (pp_list Format.pp_print_int)
        s)

(* One memo gives, for each of several movements of any kind, at a first call
   and at a repeat, what no memo gives: over the result's ranges, and over its
   first element's constant index. *)
let memo_law moves =
  let kind (m : Ops.movement) =
    match m with
    | Reshape _ -> 0
    | Expand _ -> 1
    | Pad _ -> 2
    | Shrink _ -> 3
    | Permute _ -> 4
  in
  cover "movements of two kinds"
    (List.length
       (List.sort_uniq compare (List.map (fun (_, m) -> kind m) moves))
    > 1);
  let calls =
    List.concat_map
      (fun (in_shape, m) ->
        let out_shape = shape_of in_shape m in
        List.map
          (fun idxs -> (in_shape, m, idxs))
          [ ranges out_shape; List.map (fun _ -> Ops.int 0) out_shape ])
      moves
  in
  let memo = Indexing.memo () in
  let check msg (in_shape, m, idxs) =
    equal (list Uops.uop) ~msg (apply in_shape m idxs)
      (Indexing.apply_movement_op ~memo (ints in_shape) m idxs)
  in
  List.iter (check "first") calls;
  List.iter (check "repeat") calls

let mixed_movements =
  Gen.(
    list ~size:(int_range 2 6)
      (let* kind = of_list [ `Shrink; `Permute; `Expand; `Pad; `Reshape ] in
       one kind))

(* An index along a loop whose bound simplifies: it selects twice by one
   condition. *)
let leaves_loops_whole (_, in_shape, m) =
  let c = Ops.variable "c" (z 0) (z 4) and d = Ops.variable "d" (z 0) (z 4) in
  let some = Ops.O.(int 0 < c) in
  let n = Ops.where some Ops.O.(c + Ops.where some d c) (Ops.int 0) in
  let loop = range (Sym n) 0 in
  let moved = Indexing.apply_movement_op (ints in_shape) m [ loop ] in
  equal (list Uops.uop) [ loop ]
    (Ops.Nodes.to_list (Ops.ranges (Ops.sink moved)))

(* The row [rows[i]] of three rows of four elements laid flat, whose row the
   compiler has no bounds for. *)
let loaded_row () =
  let row = Ops.index (index 1 3) [ range (Int 3) 0 ] and j = range (Int 4) 1 in
  equal (list Uops.uop)
    [ Ops.O.((row * int 4) + j) ]
    (Indexing.apply_movement_op (ints [ 12 ])
       (Reshape (ints [ 3; 4 ]))
       [ row; j ]);
  equal (list Uops.uop) [ row; j ]
    (Indexing.apply_movement_op
       (ints [ 3; 4 ])
       (Reshape (ints [ 12 ]))
       [ Ops.O.((row * int 4) + j) ])

(* Movements at an offset of a type that does not count to the end of the axis.
   The elements of a source are the numbers from 1, and 0 pads them. *)

let offset dt = Ops.variable ~dtype:dt "offset" (z 0) (Dtype.max dt)
let elements_of n = Shape.param ~shape:[ Int n ] 0 Int32

(* The element at the place [k] of [moved], movements of a source of [n], the
   offset being [at]. *)
let element n moved ~at k =
  let rec read u idxs =
    if Ops.op u = Op.Param then Ops.index u idxs
    else
      let x = Ops.nth u 0 in
      read x (Indexing.apply_movement_op (Shape.shape x) (Shape.marg u) idxs)
  in
  let place = Ops.variable "place" (z 0) (z (1 lsl 20)) in
  Interpreter.eval
    ~vars:[ ("offset", z at); ("place", z k) ]
    ~buffers:[ (0, elements [ n ]) ]
    (read (Shape.simplify ~rules:Shape.mop_cleanup moved) [ place ])

let at_offset (dt, n, at, _) = Format.asprintf "%d of %d by %a" at n Dtype.pp dt
let consts = list Dtypes.const

let pads_at (dt, n, at, cells) =
  let moved = Shape.mop (elements_of 3) (Pad [ (Sym (offset dt), Int n) ]) in
  let holds k = element 3 moved ~at k in
  equal consts
    (List.map (fun (_, v) -> z v) cells)
    (List.map (fun (k, _) -> holds k) cells);
  let others =
    List.filter
      (fun k -> not (List.mem_assoc k cells))
      (List.init (min n 300) Fun.id)
  in
  equal consts (List.map (fun _ -> z 0) others) (List.map holds others)

let shrinks_at first (dt, n, at, cells) =
  let source = Shape.shrink (elements_of n) [ Some (Int first, Int n) ] in
  let moved = Shape.mop source (Shrink [ (Sym (offset dt), Int 3) ]) in
  equal consts (List.map z cells) (List.init 3 (element n moved ~at))

let holds_the_rest (dt, n, at, left) =
  match
    Shape.shape (Shape.shrink (elements_of n) [ Some (Sym (offset dt), Int n) ])
  with
  | [ Sym size ] ->
      equal Dtypes.const (z left)
        (Interpreter.eval ~vars:[ ("offset", z at) ] size)
  | _ -> fail "one symbolic size"

(* A pad of 3 elements by an offset before them and by the rest after. *)
let pads_around (dt, n, at, cells) =
  let after = n - at - 3 in
  let moved = Shape.pad (elements_of 3) [ Some (Sym (offset dt), Int after) ] in
  (match Shape.shape moved with
  | [ Sym size ] ->
      equal ~msg:"its size" Dtypes.const (z n)
        (Interpreter.eval ~vars:[ ("offset", z at) ] size)
  | _ -> fail "one symbolic size");
  equal consts
    (List.map (fun (_, v) -> z v) cells)
    (List.map (fun (k, _) -> element 3 moved ~at k) cells)

let keeps_a_run dt =
  let o : Ops.sint = Sym (offset dt) in
  let stop = Shape.Sint.(o + Int 3) in
  match Shape.shape (Shape.shrink (elements_of 300) [ Some (o, stop) ]) with
  | [ Int size ] -> equal int 3 size
  | _ -> fail "a size that is not known"

(* A pad by less than nothing drops the first elements. *)
let drops (dt, n, by, left, first) =
  let before = Ops.variable ~dtype:dt "offset" (Dtype.min dt) (z (-1)) in
  let moved = Shape.pad (elements_of n) [ Some (Sym before, Int 0) ] in
  (match Shape.shape moved with
  | [ Sym size ] ->
      equal ~msg:"its size" Dtypes.const (z left)
        (Interpreter.eval ~vars:[ ("offset", z by) ] size)
  | _ -> fail "one symbolic size");
  equal ~msg:"its first" Dtypes.const (z first) (element n moved ~at:by 0)

(* An end that a caller writes with the operations of nodes, in the offset's own
   type, whatever the offset. *)
let keeps_a_built_run () =
  let o =
    Ops.variable ~dtype:Int32 "offset" (Dtype.min Int32) (Dtype.max Int32)
  in
  let stop = Ops.O.(o + Ops.int 3) in
  match
    Shape.shape (Shape.shrink (elements_of 300) [ Some (Sym o, Sym stop) ])
  with
  | [ Int size ] -> equal int 3 size
  | _ -> fail "a size that is not known"

let past_the_type =
  group "at an offset of a type that does not count the axis"
    Dtype.
      [
        cases "a pad holds the elements it moves" ~id:at_offset
          [
            (Uint8, 300, 0, [ (0, 1); (1, 2); (2, 3) ]);
            (Uint8, 300, 254, [ (254, 1); (255, 2); (256, 3) ]);
            (Uint8, 300, 255, [ (255, 1); (256, 2); (257, 3) ]);
            (Int8, 172, 126, [ (126, 1); (127, 2); (128, 3) ]);
            (Int8, 172, 127, [ (127, 1); (128, 2); (129, 3) ]);
            ( Uint16,
              65_836,
              65_534,
              [
                (65_533, 0); (65_534, 1); (65_535, 2); (65_536, 3); (65_537, 0);
              ] );
            ( Int16,
              33_068,
              32_766,
              [
                (32_765, 0); (32_766, 1); (32_767, 2); (32_768, 3); (32_769, 0);
              ] );
          ]
          pads_at;
        cases "a shrink reads the elements it moves" ~id:at_offset
          [
            (Uint8, 300, 0, [ 1; 2; 3 ]);
            (Uint8, 300, 254, [ 255; 256; 257 ]);
            (Int8, 172, 127, [ 128; 129; 130 ]);
            (Uint16, 65_836, 65_535, [ 65_536; 65_537; 65_538 ]);
            (Int16, 33_068, 32_767, [ 32_768; 32_769; 32_770 ]);
          ]
          (shrinks_at 0);
        cases "a shrink of all but 3 elements reads those it moves"
          ~id:at_offset
          [
            (Uint8, 300, 0, [ 4; 5; 6 ]);
            (Uint8, 300, 254, [ 258; 259; 260 ]);
            (Int8, 172, 126, [ 130; 131; 132 ]);
            (Uint16, 65_836, 65_534, [ 65_538; 65_539; 65_540 ]);
            (Int16, 33_068, 32_766, [ 32_770; 32_771; 32_772 ]);
          ]
          (shrinks_at 3);
        cases "a pad by an offset and more holds the elements it moves"
          ~id:at_offset
          [
            (Uint8, 303, 200, [ (199, 0); (200, 1); (202, 3); (203, 0) ]);
            (Uint8, 358, 255, [ (254, 0); (255, 1); (257, 3); (258, 0) ]);
            (Int8, 230, 127, [ (126, 0); (127, 1); (129, 3); (130, 0) ]);
            (Uint16, 65_638, 65_535, [ (65_535, 1); (65_537, 3); (65_538, 0) ]);
            (Int16, 32_870, 32_767, [ (32_767, 1); (32_769, 3); (32_770, 0) ]);
          ]
          pads_around;
        cases "a shrink from an offset to 3 past it holds 3 elements"
          ~id:Dtype.name
          [ Uint8; Int8; Uint16; Int16; Int32 ]
          keeps_a_run;
        test "a shrink from any int32 to a node 3 past it holds 3 elements"
          keeps_a_built_run;
        cases "a pad by a negative offset drops the elements before it"
          ~id:(fun (dt, n, by, _, _) ->
            Format.asprintf "%d of %d by %a" by n Dtype.pp dt)
          [
            (Int8, 300, -1, 299, 2);
            (Int8, 300, -127, 173, 128);
            (Int8, 300, -128, 172, 129);
            (Int16, 33_000, -32_768, 232, 32_769);
          ]
          drops;
        cases "a shrink to the end holds what is left" ~id:at_offset
          [
            (Uint8, 256, 0, 256);
            (Uint8, 256, 255, 1);
            (Uint8, 300, 10, 290);
            (Int8, 128, 0, 128);
            (Int8, 172, 127, 45);
            (Uint16, 65_536, 0, 65_536);
            (Int16, 32_768, 1, 32_767);
          ]
          holds_the_rest;
      ]

let apply_movement_op =
  group "apply_movement_op"
    [
      past_the_type;
      movement_goldens;
      prop "a shrink's index reads the element it moves" (one `Shrink) index_law;
      prop "a permute's index reads the element it moves" (one `Permute)
        index_law;
      prop "an expand's index reads the element it moves" (one `Expand)
        index_law;
      prop "a pad's index reads the element it moves" (one `Pad) pad_law;
      prop "a reshape's index reads the element it moves" (one `Reshape)
        index_law;
      prop "the indices of two shrinks compose" (two `Shrink) composition_law;
      prop "the indices of two permutes compose" (two `Permute) composition_law;
      prop "the indices of two expands compose" (two `Expand) composition_law;
      prop "the indices of two pads compose" (two `Pad) composition_law;
      prop "the indices of two reshapes compose" (two `Reshape) composition_law;
      cases "leaves the loops of its index whole through"
        ~id:(fun (name, _, _) -> name)
        [
          ("a reshape", [ 4; 4 ], Ops.Reshape (ints [ 16 ]));
          ("a pad", [ 8 ], Ops.Pad [ (Int 1, Int 11) ]);
        ]
        leaves_loops_whole;
      test "a row loaded from storage takes no remainder" loaded_row;
      prop
        "with a memo, each index is the one without it, at a first call and a \
         repeat"
        mixed_movements memo_law;
    ]

(* stack_select *)

(* [lanes n] is [n] lanes, lane [k] holding [k]. The index ranges far beyond
   them, so that its bounds fold no selection. *)
let lanes n = List.init n (fun k -> Ops.float ~dtype:Float32 (float_of_int k))
let lane_index () = Ops.variable "i" (z (-4096)) (z 4096)

let selected n i =
  Interpreter.eval
    ~vars:[ ("i", z i) ]
    (Indexing.stack_select (lane_index ()) (lanes n))

let pp_lanes_at ppf (n, i) = Format.fprintf ppf "%d lanes at %d" n i

let outside =
  Gen.(
    let* n = int_range 1 40 in
    let+ i = one_of [ int_range (-1000) (-1); int_range n (n + 1000) ] in
    (n, i))
  |> Gen.with_pp pp_lanes_at

let stack_select =
  group "stack_select"
    [
      test "of two lanes is where (i mod 2 < 1) l0 l1" (fun () ->
          let i = lane_index () and l0 = Ops.float 1. and l1 = Ops.float 2. in
          equal Uops.uop
            (Ops.where Ops.O.(i % int 2 < int 1) l0 l1)
            (Indexing.stack_select i [ l0; l1 ]));
      prop "selects the lane at each index" ~examples:[ 1; 2; 3; 257 ]
        (Gen.int_range 1 40) (fun n ->
          List.iter
            (fun i ->
              equal Dtypes.const ~msg:(Printf.sprintf "at %d" i)
                (`Float (float_of_int i))
                (selected n i))
            (List.init n Fun.id));
      prop "an index outside the lanes selects one of them" outside
        (fun (n, i) ->
          cover "below the lanes" (i < 0);
          cover "above the lanes" (i >= n);
          satisfies ~claim:"one of the lanes" Dtypes.const
            (fun v ->
              List.init n (fun k -> `Float (float_of_int k)) |> List.mem v)
            (selected n i));
      test "raises on no lanes" (fun () ->
          let i = lane_index () in
          raises_match Exn.invalid_arg (fun () -> Indexing.stack_select i []));
    ]

let () =
  exit (run "Tolk.Indexing" [ is_gather; apply_movement_op; stack_select ])
