(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* to_device and copy of views on a GPU whose memory the host does not address:
   the GPU packs them, or the host gathers their runs. They skip without such a
   GPU. Copies of no element run on any GPU. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module M = Nx_array.Move
module B = Rig.Buffer

let layout = Testable.make ~pp:L.pp ~equal:L.equal
let device = Testable.make ~pp:Rig.pp ~equal:Rig.equal
let gpu = lazy (Result.to_option (Rig_gpus.first ()))

let off_host () =
  match Lazy.force gpu with
  | Some d when not (Rig.reaches Rig.host d) -> d
  | Some _ -> skip ~reason:"the host addresses the GPU's memory" ()
  | None -> skip ~reason:"no GPU" ()

let slice rs a =
  Option.get
    (A.move
       (M.Slice
          (Iarray.of_list
             (List.map
                (fun (start, count, step) -> { M.start; count; step })
                rs)))
       a)

let iota dt s =
  let n = Iarray.fold_left ( * ) 1 s in
  A.of_array dt s
    (Array.init n (fun i -> D.of_float dt (float_of_int (i mod 7))))

(* [v] on [d] has [want]'s layout and [v]'s elements, read on the host. *)
let moves name d want v =
  let c = A.to_device d v in
  equal ~msg:(name ^ ": layout") layout want (A.layout c);
  let back x = A.to_array (A.to_device Rig.host x) in
  equal ~msg:(name ^ ": elements") (array int) (back v) (back c)

let test_views () =
  let d = off_host () in
  let m = A.to_device d (iota D.Int16 [| 8; 8 |]) in
  let column = slice [ (0, 8, 1); (2, 1, 1) ] m in
  let views =
    [
      ("column", L.v ~strides:[| 1; 0 |] [| 8; 1 |], column);
      ( "transposed slice",
        L.v ~strides:[| 1; 3 |] [| 3; 4 |],
        Option.get
          (A.move (M.Permute [| 1; 0 |]) (slice [ (0, 4, 2); (1, 3, 2) ] m)) );
      ( "broadcast of a column",
        L.v ~strides:[| 1; 0 |] [| 8; 4 |],
        Option.get (A.move (M.Broadcast [| 8; 4 |]) column) );
      ( "reversed column",
        L.v ~offset:7 ~strides:[| -1; 0 |] [| 8; 1 |],
        slice [ (7, 8, -1); (5, 1, 1) ] m );
    ]
  in
  List.iter
    (fun (name, want, v) ->
      moves (name ^ " to the host") Rig.host want v;
      moves (name ^ " on the GPU") d want v)
    views;
  let q = A.to_device d (iota D.Int4 [| 4; 4 |]) in
  let want = L.v ~strides:[| 1; 0 |] [| 4; 1 |] in
  moves "int4 column to the host" Rig.host want
    (slice [ (0, 4, 1); (1, 1, 1) ] q);
  moves "int4 column on the GPU" d want (slice [ (0, 4, 1); (1, 1, 1) ] q)

(* A copy of a view of a GPU's memory is a fresh C-contiguous array on the GPU
   holding the view's elements. *)
let test_copy () =
  let d = off_host () in
  let m = A.to_device d (iota D.Int16 [| 8; 8 |]) in
  let back x = A.to_array (A.to_device Rig.host x) in
  List.iter
    (fun (name, v) ->
      let c = A.copy v in
      equal ~msg:(name ^ ": device") device d (A.device c);
      equal ~msg:(name ^ ": layout") layout
        (L.contiguous (L.shape (A.layout v)))
        (A.layout c);
      satisfies ~msg:name ~claim:"shares no byte with the source" pass
        (fun c -> not (B.overlaps (A.buffer c) (A.buffer m)))
        c;
      equal ~msg:(name ^ ": elements") (array int) (back v) (back c))
    [
      ("whole", m);
      ("column", slice [ (0, 8, 1); (2, 1, 1) ] m);
      ("transposed", Option.get (A.move (M.Permute [| 1; 0 |]) m));
    ]

(* A copy or a transfer of no element moves nothing, whatever its elements'
   width and the memory of its arrays. *)
let test_empty () =
  let d =
    match Lazy.force gpu with Some d -> d | None -> skip ~reason:"no GPU" ()
  in
  let moves_none (D.Any dt) =
    let make d = A.create d dt [| 2; 0; 3 |] in
    let c = A.copy (make d) in
    equal ~msg:(D.name dt ^ " copy: device") device d (A.device c);
    equal
      ~msg:(D.name dt ^ " copy: layout")
      layout
      (L.contiguous [| 2; 0; 3 |])
      (A.layout c);
    A.transfer ~src:(make d) ~dst:(make d);
    A.transfer ~src:(make Rig.host) ~dst:(make d);
    A.transfer ~src:(make d) ~dst:(make Rig.host)
  in
  List.iter moves_none [ D.Any D.Int4; D.Any D.Float4_e2m1fn; D.Any D.Float32 ]

let () =
  exit
    (run "nx_array on a GPU"
       [
         test "to_device packs views of a GPU's memory" test_views;
         test "copy makes a fresh array on the GPU" test_copy;
         test "copy and transfer of no element move nothing" test_empty;
       ])
