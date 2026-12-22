(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Placing values, through Nx, against a model of which window each device
   holds. *)

open Windtrap
open Nx_support
module A = Nx_array
module M = Nx_array.Move

(* Three software devices, whose memory is the host's, and a device whose
   memory the host does not address: its windows copy through
   Rig.Buffer.copy. *)
let m d = if d = 3 then Nx_array_support.off_host () else Nx_support.memory d

module S4 = (val Nx_support.devices [ m 0; m 1; m 2; m 3 ])
module One = (val Nx.devices [ m 2 ])

let mesh = Nx.Mesh.v S4.v [ ("a", 2); ("b", 2) ]
let invalid ~by f = raises_match (Exn.invalid_arg ~sub:(by ^ ": ")) f

type value = V : (float, A.Dtype.float32_elt, 'd) Nx.t -> value

(* Placements, and the window each of their devices holds, in order: the device,
   then the first index and extent per axis. [One] is a set of S4's third device
   alone; the others are over S4. *)
type where =
  | Host
  | One
  | On
  | Split of int
  | Cuts of int * int
  | Major of int
  | Minor of int

let pp_where ppf = function
  | Host -> Format.pp_print_string ppf "host"
  | One -> Format.pp_print_string ppf "one"
  | On -> Format.pp_print_string ppf "on"
  | Split a -> Format.fprintf ppf "split %d" a
  | Cuts (x, y) -> Format.fprintf ppf "cuts %d/a %d/b" x y
  | Major x -> Format.fprintf ppf "cut %d/a" x
  | Minor x -> Format.fprintf ppf "cut %d/b" x

(* A placement over the set [v], whose devices [mesh] lays out. *)
let over (type d) (v : d Nx.Devices.t) mesh w : d Nx.Placement.t =
  match w with
  | Host | One -> invalid_arg "over: not a placement of the set"
  | On -> Nx.Placement.on v
  | Split a -> Nx.Placement.split ~axis:a v
  | Cuts (x, y) when x = y -> Nx.Placement.mesh mesh [ (x, [ "a"; "b" ]) ]
  | Cuts (x, y) -> Nx.Placement.mesh mesh [ (x, [ "a" ]); (y, [ "b" ]) ]
  | Major x -> Nx.Placement.mesh mesh [ (x, [ "a" ]) ]
  | Minor x -> Nx.Placement.mesh mesh [ (x, [ "b" ]) ]

let at = over S4.v mesh

let place w (V x) =
  match w with
  | Host -> V (Nx.place Nx.Host.on x)
  | One -> V (Nx.place One.on x)
  | On | Split _ | Cuts _ | Major _ | Minor _ -> V (Nx.place (at w) x)

let windows ?(dev = m) w shape =
  let whole = Array.map (fun n -> (0, n)) shape in
  (* Tile [j] of [tiles]: [n / tiles] elements, one more where
     [j < n mod tiles], after those of the tiles before it. *)
  let cut axis tiles j (b : (int * int) array) =
    let n = shape.(axis) in
    let q = n / tiles and r = n mod tiles in
    b.(axis) <- ((j * q) + Int.min j r, q + if j < r then 1 else 0);
    b
  in
  match w with
  | Host -> [ (Rig.host, whole) ]
  | One -> [ (m 2, whole) ]
  | On -> List.init 4 (fun d -> (dev d, whole))
  | Split a -> List.init 4 (fun d -> (dev d, cut a 4 d (Array.copy whole)))
  | Cuts (x, y) when x = y ->
      List.init 4 (fun d -> (dev d, cut x 4 d (Array.copy whole)))
  | Cuts (x, y) ->
      List.init 4 (fun d ->
          (dev d, cut y 2 (d mod 2) (cut x 2 (d / 2) (Array.copy whole))))
  | Major x ->
      List.init 4 (fun d -> (dev d, cut x 2 (d / 2) (Array.copy whole)))
  | Minor x ->
      List.init 4 (fun d -> (dev d, cut x 2 (d mod 2) (Array.copy whole)))

let where_of rank =
  let axis = Gen.int_range 0 (rank - 1) in
  Gen.with_pp pp_where
    (Gen.one_of
       [
         Gen.of_list [ Host; One; On ];
         Gen.map (fun a -> Split a) axis;
         Gen.map (fun (x, y) -> Cuts (x, y)) (Gen.pair axis axis);
         Gen.map (fun x -> Major x) axis;
         Gen.map (fun x -> Minor x) axis;
       ])

(* Host values whose arrays lie in C order, transposed, or broadcast along axis
   0. *)
type layout = Contiguous | Transposed | Broadcast

let pp_layout ppf l =
  Format.pp_print_string ppf
    (match l with
    | Contiguous -> "contiguous"
    | Transposed -> "transposed"
    | Broadcast -> "broadcast")

let floats shape = Array.init (Array.fold_left ( * ) 1 shape) float_of_int

let source layout shape =
  let r = Array.length shape in
  let of_shape s = A.of_array A.Dtype.Float32 (Iarray.of_array s) (floats s) in
  let view m a = Option.get (A.move m a) in
  match layout with
  | Contiguous -> of_shape shape
  | Transposed ->
      let rev a = Array.init r (fun i -> a.(r - 1 - i)) in
      view
        (M.Permute (Iarray.of_array (rev (Array.init r Fun.id))))
        (of_shape (rev shape))
  | Broadcast ->
      let row = Array.mapi (fun i n -> if i = 0 then 1 else n) shape in
      view (M.Broadcast (Iarray.of_array shape)) (of_shape row)

let host shape =
  V
    (Nx.Repr.of_array Nx.Host.v
       (A.of_array A.Dtype.Float32 (Iarray.of_array shape) (floats shape)))

(* The elements of window [b] of [shape] in C order, from [xs], the whole's
   elements in C order. *)
let expected xs shape b =
  let r = Array.length shape in
  let out = ref [] in
  let rec go a off =
    if a = r then out := xs.(off) :: !out
    else
      let start, n = b.(a) in
      for i = start to start + n - 1 do
        go (a + 1) ((off * shape.(a)) + i)
      done
  in
  go 0 0;
  List.rev !out

let shards (V x) = Iarray.to_array ((Nx.Repr.shards ~by:"test" x))

(* [a]'s elements, read on the host. *)
let elements a =
  if Rig.reaches Rig.host (A.device a) then A.to_array a
  else A.to_array (A.to_device Rig.host a)

(* [x] holds, on each device of [w], that device's window of [xs]. *)
let holds ?dev xs shape w x =
  let arrays = shards x in
  let ws = windows ?dev w shape in
  equal int ~msg:"one array per device" (List.length ws) (Array.length arrays);
  List.iteri
    (fun j (d, b) ->
      equal string ~msg:"its device" (Rig.name d)
        (Rig.name (A.device arrays.(j)));
      equal (list float_exact) ~msg:"its window" (expected xs shape b)
        (Array.to_list (elements arrays.(j))))
    ws

(* Each array of [y], at [w], shares the memory of an array of [x] or holds no
   more than its window's bytes. *)
let allocates_its_window shape x w y =
  let sources = shards x and arrays = shards y in
  let shared a =
    Array.exists
      (fun s -> Rig.Buffer.overlaps (A.buffer s) (A.buffer a))
      sources
  in
  let ws = windows w shape in
  cover "a destination that copies"
    (List.exists Fun.id (List.mapi (fun j _ -> not (shared arrays.(j))) ws));
  List.iteri
    (fun j (_, b) ->
      let a = arrays.(j) in
      if not (shared a) then begin
        let n = Array.fold_left (fun n (_, k) -> n * k) 1 b in
        at_most int ~msg:"its buffer's bytes"
          ~than:(A.Dtype.bytes A.Dtype.Float32 n)
          (Rig.Buffer.length (A.buffer a))
      end)
    ws

let shape_of rank =
  Gen.array ~size:(Gen.constant rank) (Gen.of_list [ 0; 1; 3; 4; 5; 8 ])

let layouts = Gen.of_list [ Contiguous; Transposed; Broadcast ]

(* Any shape of rank 1 to 3, layout and two placements. *)
let any_case =
  Gen.bind (Gen.int_range 1 3) (fun rank ->
      Gen.map
        (fun ((s, l), (w, w')) -> (s, l, w, w'))
        (Gen.pair
           (Gen.pair (shape_of rank) layouts)
           (Gen.pair (where_of rank) (where_of rank))))

(* A contiguous source of rank 2 or 3 and no extent below 4, split along its
   last axis, so that the fourth device's window skips elements, then split
   along another axis or more coarsely along the same. *)
let packing =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = array ~size:(constant rank) (of_list [ 4; 5; 8 ]) in
  let last = rank - 1 in
  let+ w' =
    one_of
      [ map (fun a -> Split a) (int_range 0 (last - 1)); constant (Minor last) ]
  in
  (s, Contiguous, Split last, w')

(* A split along an axis of 3 elements, whose fourth window is empty. *)
let emptied =
  let open Gen in
  let* rank = int_range 1 3 in
  let* s = shape_of rank and+ l = layouts in
  let+ a = int_range 0 (rank - 1) and+ w' = where_of rank in
  let s = Array.mapi (fun i n -> if i = a then 3 else n) s in
  (s, l, Split a, w')

(* Any case half the time; otherwise one of two cases that the laws cover
   and [any_case] seldom draws, each a quarter of the time. The first is a
   window packed into memory the host does not address, then a split along
   another axis or a coarser one along the same, which [any_case] draws one
   time in 11, 80 and 35. The second is an empty window, which [any_case]
   draws one time in 5. *)
let case =
  Gen.with_pp
    (fun ppf (s, l, w, w') ->
      Format.fprintf ppf "%a [%s] at %a then %a" pp_layout l
        (String.concat "; " (Array.to_list (Array.map string_of_int s)))
        pp_where w pp_where w')
    (Gen.frequency [ (2, any_case); (1, packing); (1, emptied) ])

let split = function
  | Split _ | Cuts _ | Major _ | Minor _ -> true
  | Host | One | On -> false

(* Whether the fourth device's window of [a], of shape [s], at [w] reaches
   more of [a]'s elements than it holds: placing then packs its elements into
   memory the host does not address. *)
let packed a s w =
  match windows w s with
  | [ _; _; _; (_, b) ] ->
      let range (start, count) = { M.start; count; step = 1 } in
      let v =
        Option.get (A.move (M.Slice (Iarray.of_array (Array.map range b))) a)
      in
      let lo, hi = A.Layout.span (A.layout v) in
      let n = Array.fold_left (fun n (_, k) -> n * k) 1 b in
      n > 0 && hi - lo > n
  | _ -> false

(* [x] placed at [w] lies there. *)
let lies w (V x) =
  let at_p p =
    equal ~msg:"where it lies" (placement ()) p (Nx.placement (Nx.place p x))
  in
  match w with
  | Host -> at_p Nx.Host.on
  | One -> at_p One.on
  | On | Split _ | Cuts _ | Major _ | Minor _ -> at_p (at w)

let laws =
  [
    prop "a host value placed lies there, each device holding its window" case
      (fun (s, l, w, _) ->
        cover "split" (split w);
        let counts a = List.map (fun (_, b) -> snd b.(a)) (windows w s) in
        let axes = List.init (Array.length s) Fun.id in
        cover "windows of two extents along an axis"
          (List.exists
             (fun a -> List.length (List.sort_uniq compare (counts a)) > 1)
             axes);
        cover "an empty window of a non-empty axis"
          (List.exists (fun a -> s.(a) > 0 && List.mem 0 (counts a)) axes);
        let a = source l s in
        cover "a window packed into memory the host does not address"
          (packed a s w);
        let x = V (Nx.Repr.of_array Nx.Host.v a) in
        lies w x;
        holds (A.to_array a) s w (place w x));
    prop ~count:500 "each device holds its window after a second placement" case
      (fun (s, l, w, w') ->
        cover "a change of arrangement" (w <> w');
        cover "split to split on another axis"
          (match (w, w') with Split a, Split b -> a <> b | _ -> false);
        cover "a coarser split of one axis"
          (match (w, w') with Split a, Minor b -> a = b | _ -> false);
        cover "a strided source" (l <> Contiguous && split w');
        let a = source l s in
        let x = V (Nx.Repr.of_array Nx.Host.v a) in
        holds (A.to_array a) s w' (place w' (place w x)));
    prop ~count:500 "each device allocates no more than its window" case
      (fun (s, l, w, w') ->
        cover "split to split on another axis"
          (match (w, w') with Split a, Split b -> a <> b | _ -> false);
        let x = V (Nx.Repr.of_array Nx.Host.v (source l s)) in
        let y = place w x in
        allocates_its_window s x w y;
        allocates_its_window s y w' (place w' y));
    prop "a value placed and placed back on the host keeps its elements" case
      (fun (s, l, w, _) ->
        let a = source l s in
        let (V back) =
          place Host (place w (V (Nx.Repr.of_array Nx.Host.v a)))
        in
        equal
          (Nx_support.elements A.Dtype.Float32)
          (Array.to_list (A.to_array a))
          (Array.to_list
             (A.to_array (require_some (Nx.Repr.array ~by:"test" back)))));
  ]

(* Reading one element *)

(* The fourth device alone: a set whose memory the host does not address. *)
module Off = (val Nx.devices [ m 3 ])

(* Where a value read by {!Nx.item} lies: a placement of [where], or the
   fourth device alone. *)
type reading = Placed of where | Off_host

let item_case =
  Gen.with_pp
    (fun ppf (s, l, r, donated) ->
      Format.fprintf ppf "%a [%s] %a%s" pp_layout l
        (String.concat "; " (Array.to_list (Array.map string_of_int s)))
        (fun ppf -> function
          | Placed w -> Format.fprintf ppf "at %a" pp_where w
          | Off_host -> Format.pp_print_string ppf "off the host")
        r
        (if donated then ", donated" else ""))
    (Gen.bind (Gen.int_range 1 3) (fun rank ->
         Gen.map
           (fun ((s, l), (r, d)) -> (s, l, r, d))
           (Gen.pair
              (Gen.pair (shape_of rank)
                 (Gen.of_list [ Contiguous; Transposed; Broadcast ]))
              (Gen.pair
                 (Gen.one_of
                    [
                      Gen.map (fun w -> Placed w) (where_of rank);
                      Gen.constant Off_host;
                    ])
                 Gen.bool))))

(* The index of C-order position [i] of [s]. *)
let unravel s i =
  let r = Array.length s in
  let index = Array.make r 0 and rest = ref i in
  for a = r - 1 downto 0 do
    index.(a) <- !rest mod s.(a);
    rest := !rest / s.(a)
  done;
  index

let law_item (s, l, r, donated) =
  let x = V (Nx.Repr.of_array Nx.Host.v (source l s)) in
  let (V y) =
    match r with
    | Placed w -> place w x
    | Off_host ->
        let (V x) = x in
        V (Nx.place Off.on x)
  in
  cover "split with tiles of two extents along an axis"
    (match r with
    | Placed w ->
        let counts a = List.map (fun (_, b) -> snd b.(a)) (windows w s) in
        split w
        && List.exists
             (fun a -> List.length (List.sort_uniq compare (counts a)) > 1)
             (List.init (Array.length s) Fun.id)
    | Off_host -> false);
  cover "off the host" (match r with Off_host -> true | Placed _ -> false);
  cover "donated" donated;
  let y = if donated then Nx.donate y else y in
  let xs = Nx.to_array y in
  Array.iteri
    (fun i e ->
      let index = unravel s i in
      let from_end = Array.mapi (fun a p -> p - s.(a)) index in
      let msg = Format.asprintf "at %a" pp_ints index in
      equal ~msg float_exact e (Nx.item (Array.to_list index) y);
      equal ~msg float_exact e (Nx.item (Array.to_list from_end) y))
    xs

let item_law =
  prop ~count:200
    "item is to_array's element at every index, wherever the value lies"
    item_case law_item

(* A packed or narrow dtype across a change of arrangement: by runs where whole
   bytes copy, element by element where a window's column is half a byte. *)
type narrow = Narrow : ('v, 's) A.Dtype.t * (int -> 'v) -> narrow

let narrows =
  List.concat_map
    (fun n -> [ (n, [| 4; 8 |]); (n, [| 4; 4 |]) ])
    [
      Narrow (A.Dtype.Int4, Fun.id);
      Narrow (A.Dtype.Uint4, Fun.id);
      Narrow (A.Dtype.Bit, fun i -> i mod 2 = 0);
      Narrow (A.Dtype.Int16, Fun.id);
      Narrow (A.Dtype.Bool, fun i -> i mod 3 = 0);
    ]

let narrow_id (Narrow (dt, _), shape) =
  Format.asprintf "%s %a" (A.Dtype.name dt) pp_ints shape

let law_narrow (Narrow (dt, of_int), shape) =
  let xs =
    Array.init (Array.fold_left ( * ) 1 shape) (fun i -> of_int (i mod 7))
  in
  let x =
    Nx.Repr.of_array Nx.Host.v (A.of_array dt (Iarray.of_array shape) xs)
  in
  let y = Nx.place (S4.split ~axis:1) (Nx.place (S4.split ~axis:0) x) in
  let back = Nx.place Nx.Host.on y in
  equal (Nx_support.elements dt) (Array.to_list xs)
    (Array.to_list (A.to_array (require_some (Nx.Repr.array ~by:"test" back))))

let sharing =
  group "sharing"
    [
      test "a value already at a placement keeps its arrays" (fun () ->
          let (V x) = place On (host [| 4 |]) in
          let a = Nx.Repr.shards ~by:"test" x in
          let b = Nx.Repr.shards ~by:"test" (Nx.place S4.on x) in
          satisfies pass ~claim:"each array is the source's"
            (Iarray.for_all2 ( == ) a) b);
      test "a set over the host's device reads the host's array" (fun () ->
          let module Fast =
            (val Nx.devices ~kernels:(module Nx_cpu) [ Rig.host ])
          in
          let (V x) = host [| 4 |] in
          let a = require_some (Nx.Repr.array ~by:"test" x) in
          let b =
            require_some (Nx.Repr.array ~by:"test" (Nx.place Fast.on x))
          in
          satisfies pass ~claim:"is the host's array" (( == ) a) b);
      test "a device that maps the host's memory borrows it" (fun () ->
          let (V x) = host [| 1024 |] in
          let a = require_some (Nx.Repr.array ~by:"test" x) in
          let b = (Nx.Repr.shards ~by:"test" (Nx.place S4.on x)) in
          satisfies pass ~claim:"overlaps the host's buffer"
            (Rig.Buffer.overlaps (A.buffer a))
            (A.buffer (Iarray.get b 1)));
      test "an empty window holds no memory of the value's" (fun () ->
          let (V x) = host [| 1 |] in
          let a = require_some (Nx.Repr.array ~by:"test" x) in
          let b =
            (Nx.Repr.shards ~by:"test" (Nx.place (S4.split ~axis:0) x))
          in
          for j = 1 to 3 do
            let e = A.buffer (Iarray.get b j) in
            satisfies pass ~claim:"shares none of the host's buffer"
              (fun e -> not (Rig.Buffer.overlaps (A.buffer a) e))
              e;
            equal int ~msg:"its bytes" 0 (Rig.Buffer.length e)
          done);
      cases "a change of arrangement keeps a packed or narrow dtype's elements"
        ~id:narrow_id narrows law_narrow;
    ]

type ('v, 's, 'd) Nx.Prim.payload += Mark : ('v, 's, 'd) Nx.Prim.payload

(* An operation of a kind, on a value of any set. *)
type kind = { run : 'd. (float, A.Dtype.float32_elt, 'd) Nx.t -> unit }

let refusals =
  group "refusals"
    [
      test "a split of an axis the value lacks raises" (fun () ->
          let (V x) = host [| 6 |] in
          invalid ~by:"Nx.place" (fun () -> Nx.place (S4.split ~axis:1) x));
      test "so does the operation, naming its caller" (fun () ->
          let (V x) = host [| 6 |] in
          invalid ~by:"test" (fun () ->
              Nx.Prim.eval ~by:"test" (Place (S4.split ~axis:1, x))));
      test "so do its results, before one is made" (fun () ->
          let (V x) = host [| 6 |] in
          invalid ~by:"test" (fun () ->
              Nx.Prim.results ~by:"test"
                (fun _ _ -> fail "a result is made")
                (Place (S4.split ~axis:1, x))));
      test "a traced value split along an axis it lacks raises" (fun () ->
          let (V x) = host [| 6 |] in
          let form = { (Nx.Prim.form x) with placement = S4.split ~axis:1 } in
          let rule i ~by op =
            Nx.Prim.results ~by (fun _ f -> Nx.Prim.traced i f Mark) op
          in
          Nx.Prim.interpret ~name:"test" Nx.Prim.Values rule (fun i ->
              invalid ~by:"Nx.Prim.traced" (fun () ->
                  Nx.Prim.traced i form Mark)));
      test "a lost device raises when placed from, and its facts answer"
        (fun () ->
          let d = Result.get_ok (Rig.software "nx-place-lost") in
          let module L = (val Nx.devices [ d ]) in
          let x = Nx.Repr.of_array L.v (A.create d A.Dtype.Float32 [| 4 |]) in
          Rig.close d;
          raises_match
            (function Rig.Lost _ -> true | _ -> false)
            (fun () -> Nx.place Nx.Host.on x);
          equal (array int) [| 4 |] (Nx.shape x);
          equal string "nx-place-lost"
            (Format.asprintf "%a" Nx.Placement.pp (Nx.placement x)));
      test "every kind of operation raises a lost device, and a live one answers"
        (fun () ->
          let d = Result.get_ok (Rig.software "nx-place-lost-ops") in
          let e = Result.get_ok (Rig.software "nx-place-live-ops") in
          let module L = (val Nx.devices [ d ]) in
          let module E = (val Nx.devices [ e ]) in
          let square on =
            Nx.place on (Nx.create Nx.float32 [| 2; 2 |] [| 4.; 1.; 2.; 3. |])
          in
          let x = square L.on and y = square E.on in
          Rig.close d;
          let lost = function Rig.Lost (t, _) -> Rig.equal t d | _ -> false in
          let kinds =
            [
              ("map", { run = (fun x -> ignore (Nx.neg x)) });
              ("reduce", { run = (fun x -> ignore (Nx.sum x)) });
              ("contract", { run = (fun x -> ignore (Nx.matmul x x)) });
              ("sort", { run = (fun x -> ignore (Nx.sort x)) });
              ("fft", { run = (fun x -> ignore (Nx.rfft Nx.complex64 x)) });
              ("lu", { run = (fun x -> ignore (Nx.lu x)) });
            ]
          in
          List.iter
            (fun (name, k) ->
              raises_match ~msg:name lost (fun () -> k.run x);
              k.run y)
            kinds);
    ]

(* Reshapes of a cut value. A reshape pairs the axes of one product of the
   extents before them in order, each with the result's next axis of that
   product and of its extent, and keeps a cut of an axis on its pair. It keeps
   a cut of an unpaired axis [a] of [s], of more than one element after a
   positive product, in [t] tiles, on the result's axis of more than one
   element of that product, where [t] divides both extents: each window then
   holds whole rows on both sides. Otherwise it reads the value whole along
   that axis, which raises where the value has elements, since a device then
   needs rows it does not hold, and the result is whole along it. *)
let before s a = Array.fold_left ( * ) 1 (Array.sub s 0 a)

let lands s s' a t =
  let p = before s a in
  let run s =
    List.filter (fun x -> before s x = p) (List.init (Array.length s) Fun.id)
  in
  (* Each axis of [s]'s run with its pair, in order. *)
  let rec pairs xs ys =
    match xs with
    | [] -> []
    | x :: xs -> (
        let rec drop = function
          | [] -> None
          | y :: ys -> if s'.(y) = s.(x) then Some (y, ys) else drop ys
        in
        match drop ys with
        | Some (y, ys) -> (x, y) :: pairs xs ys
        | None -> pairs xs ys)
  in
  match List.assoc_opt a (pairs (run s) (run s')) with
  | Some a' -> Some a'
  | None when p > 0 && s.(a) > 1 -> (
      match List.find_opt (fun a' -> s'.(a') > 1) (run s') with
      | Some a' when s.(a) mod t = 0 && s'.(a') mod t = 0 -> Some a'
      | Some _ | None -> None)
  | None -> None

(* [w] with each cut that lands on no axis of [s'] undone and, [~moved], each
   other moved to the axis it lands on: where a reshape of [s] to [s'] reads
   a value at [w], and where its result lies. *)
let landed ~moved s s' w =
  let at a t =
    Option.map (fun a' -> if moved then a' else a) (lands s s' a t)
  in
  match w with
  | Host | One | On -> w
  | Split a -> ( match at a 4 with Some a -> Split a | None -> On)
  | Cuts (x, y) when x = y -> (
      match at x 4 with Some x -> Cuts (x, x) | None -> On)
  | Cuts (x, y) -> (
      match (at x 2, at y 2) with
      | Some x, Some y -> Cuts (x, y)
      | Some x, None -> Major x
      | None, Some y -> Minor y
      | None, None -> On)
  | Major x -> ( match at x 2 with Some x -> Major x | None -> On)
  | Minor y -> ( match at y 2 with Some y -> Minor y | None -> On)

(* A reshape of [s] to [s'] that merges or factors the axis [cut] of [s], past a
   unit axis or not, of a value laid out as [layout] at [w]; [wanted] is a
   placement of its result. *)
type reshape = {
  s : int array;
  s' : int array;
  merge : bool;
  unit : bool;
  cut : int;
  layout : layout;
  w : where;
  wanted : where;
}

let pp_reshape ppf c =
  Format.fprintf ppf "%a %a at %a to %a, wanted at %a" pp_layout c.layout
    pp_ints c.s pp_where c.w pp_ints c.s' pp_where c.wanted

(* [b] blocks of [r] elements between leading and trailing axes: one axis of
   [b × r] factored into [b; r], a unit axis before them or not, or merged
   from them. The cut is mostly the axis of [b × r], or of [b]. *)
let reshape_case =
  let open Gen in
  let axes = list ~size:(int_range 0 1) (of_list [ 1; 2; 3 ]) in
  let* pre = axes
  and+ post = axes
  and+ b = of_list [ 0; 1; 2; 3; 4; 6; 8; 12 ]
  and+ r = of_list [ 1; 2; 3; 4 ]
  and+ merge = bool
  and+ unit = bool in
  let pre = Array.of_list pre and post = Array.of_list post in
  let whole = Array.concat [ pre; [| b * r |]; post ] in
  let parts =
    Array.concat [ pre; (if unit then [| 1; b; r |] else [| b; r |]); post ]
  in
  let s, s' = if merge then (parts, whole) else (whole, parts) in
  let cut = Array.length pre + if merge && unit then 1 else 0 in
  let into = Array.length pre + if (not merge) && unit then 1 else 0 in
  (* A placement of a value of [s], mostly cutting its axis [major]. *)
  let where s major =
    let axis =
      frequency [ (3, constant major); (1, int_range 0 (Array.length s - 1)) ]
    in
    frequency
      [
        (2, map (fun a -> Split a) axis);
        (1, map (fun a -> Cuts (a, a)) axis);
        (2, map (fun (a, a') -> Cuts (a, a')) (pair axis axis));
        (1, map (fun (a, a') -> Cuts (a', a)) (pair axis axis));
        (1, map (fun a -> Major a) axis);
        (1, map (fun a -> Minor a) axis);
      ]
  in
  let+ w = where s cut
  and+ wanted = where s' into
  and+ layout = of_list [ Contiguous; Transposed; Broadcast ] in
  { s; s'; merge; unit; cut; layout; w; wanted }

let reshape_case = Gen.with_pp pp_reshape reshape_case

(* Four software devices, computed by nx.cpu: a reshape of a strided window
   copies it. *)
module Mem = (val Nx_support.devices (List.init 4 Nx_support.memory))

let on_mem = over Mem.v (Nx.Mesh.v Mem.v [ ("a", 2); ("b", 2) ])

(* Each cut axis of [w] with its number of tiles. *)
let cuts = function
  | Host | One | On -> []
  | Split a -> [ (a, 4) ]
  | Cuts (x, y) when x = y -> [ (x, 4) ]
  | Cuts (x, y) -> [ (x, 2); (y, 2) ]
  | Major x | Minor x -> [ (x, 2) ]

let law_reshape c =
  (* The result axis the factored or merged axis regroups into. *)
  let into =
    match lands c.s c.s' c.cut 1 with
    | Some a' when c.s'.(a') <> c.s.(c.cut) -> Some a'
    | Some _ | None -> None
  in
  let w' = landed ~moved:true c.s c.s' c.w in
  let kept =
    into <> None
    && List.exists
         (fun (a, t) -> a = c.cut && lands c.s c.s' a t <> None)
         (cuts c.w)
  in
  cover "a factoring keeps its cut" (kept && not c.merge);
  cover "a merge keeps its cut" (kept && c.merge);
  cover "a factoring past a unit axis keeps its cut"
    (kept && c.unit && not c.merge);
  cover "a cut of a strided source kept" (kept && c.layout <> Contiguous);
  cover "tiles that divide the merged extent alone raise"
    (c.merge && c.w = Split c.cut
    &&
    match into with
    | Some a' -> c.s.(c.cut) mod 4 <> 0 && c.s'.(a') mod 4 = 0
    | None -> false);
  cover "an uneven cut kept"
    (List.exists
       (fun (a, t) -> c.s.(a) mod t <> 0 && lands c.s c.s' a t <> None)
       (cuts c.w));
  cover "two cuts kept" (match w' with Cuts (x, y) -> x <> y | _ -> false);
  cover "no element" (Array.mem 0 c.s);
  let r = landed ~moved:false c.s c.s' c.w in
  let refused = r <> c.w && not (Array.mem 0 c.s) in
  cover "a cut kept beside one that raises"
    (refused && match r with Major _ | Minor _ -> true | _ -> false);
  cover "a cut that keeps no axis raises" refused;
  let a = source c.layout c.s in
  let x = Nx.place (on_mem c.w) (Nx.Repr.of_array Nx.Host.v a) in
  let x =
    if not refused then x
    else begin
      let prefix =
        Format.asprintf
          "Nx.reshape: operand 0 lies at %a and is read at %a; Nx.place ("
          Nx.Placement.pp (on_mem c.w) Nx.Placement.pp (on_mem r)
      in
      raises_match (Exn.invalid_arg ~sub:prefix) (fun () -> Nx.reshape c.s' x);
      Nx.place (on_mem r) x
    end
  in
  let y = Nx.reshape c.s' x in
  equal (placement ()) (on_mem w') (Nx.placement y);
  holds ~dev:Nx_support.memory (A.to_array a) c.s' w' (V y)

(* A reshape of a host creation, placed: each device holds its window of the
   reshaped elements. *)
let law_wanted c =
  let n = Array.fold_left ( * ) 1 c.s in
  let x = Nx.reshape c.s (Nx.arange Nx.float32 0 n 1) in
  let y = Nx.place (on_mem c.wanted) (Nx.reshape c.s' x) in
  equal (placement ()) (on_mem c.wanted) (Nx.placement y);
  holds ~dev:Nx_support.memory (floats c.s) c.s' c.wanted (V y)

(* gpt-oss's 2880 inputs are 90 blocks of 32: four devices divide the
   elements but not the blocks. *)
let blocks n =
  let s = [| 2; n; 32 |] in
  let x =
    Nx.Repr.of_array Nx.Host.v
      (A.of_array A.Dtype.Float32 (Iarray.of_array s) (floats s))
  in
  let y = Nx.reshape [| 2; n * 32 |] (Nx.place (Mem.split ~axis:1) x) in
  (Nx.placement y, y)

let reshapes =
  group "reshapes"
    [
      (* Tiles that divide the merged extent alone: a case in 55 drawn. *)
      prop ~count:1000
        ~examples:
          [
            {
              s = [| 2; 2 |];
              s' = [| 4 |];
              merge = true;
              unit = false;
              cut = 0;
              layout = Contiguous;
              w = Split 0;
              wanted = Split 0;
            };
          ]
        "a reshape keeps a cut that holds whole rows" reshape_case law_reshape;
      prop "a reshaped host creation, placed, holds each window there"
        reshape_case law_wanted;
      (* A unit axis the result drops keeps no cut: a device past the first
         tile holds none of its rows, so the reshape raises, and read where
         it names, the result keeps the paired axes' cuts. *)
      cases "unit axes cut by a mesh pair with the result's in order"
        ~id:(fun (s, w, s', _, _) ->
          Format.asprintf "%a at %a to %a" pp_ints s pp_where w pp_ints s')
        [
          ([| 1; 1 |], Cuts (0, 1), [| 1 |], Major 0, Major 0);
          ([| 1; 1 |], Cuts (0, 1), [| 1; 1; 1 |], Cuts (0, 1), Cuts (0, 1));
          ([| 1; 8 |], Cuts (0, 1), [| 8 |], Minor 1, Minor 0);
          ([| 1; 1; 4 |], Cuts (0, 1), [| 1; 4 |], Major 0, Major 0);
        ]
        (fun (s, w, s', r, w') ->
          let x =
            Nx.Repr.of_array Nx.Host.v
              (A.of_array A.Dtype.Float32 (Iarray.of_array s) (floats s))
          in
          let x = Nx.place (on_mem w) x in
          if r <> w then
            raises_match
              (Exn.invalid_arg
                 ~sub:
                   (Format.asprintf "is read at %a;" Nx.Placement.pp
                      (on_mem r)))
              (fun () -> Nx.reshape s' x);
          let y = Nx.reshape s' (Nx.place (on_mem r) x) in
          equal (placement ()) (on_mem w') (Nx.placement y);
          holds ~dev:Nx_support.memory (floats s) s' w' (V y));
      test "blocks that four devices divide stay cut when merged" (fun () ->
          let p, y = blocks 92 in
          equal (placement ()) (Mem.split ~axis:1) p;
          holds ~dev:Nx_support.memory
            (floats [| 2; 92; 32 |])
            [| 2; 2944 |] (Split 1) (V y));
      test "2880 elements of 90 blocks over four devices raise" (fun () ->
          raises
            (Invalid_argument
               "Nx.reshape: operand 0 lies at split ~axis:1 [m0; m1; m2; m3] \
                and is read at on [m0; m1; m2; m3]; Nx.place (Placement.on s) \
                x")
            (fun () -> blocks 90));
    ]

(* Axes of one element

   A cut of an axis of one element puts the element on the devices of its
   first tile alone. The operations that add or drop axes of one element
   state which ones, so a kept axis keeps its cut on the axis it becomes,
   whatever its extent: a batch of one lies, folds and raises where a batch
   of two does. *)

(* Two software devices, computed by nx.cpu. *)
module Mem2 = (val Nx_support.devices (List.init 2 Nx_support.memory))

(* The host value of [s] counting from [0] in C order. *)
let iota s =
  Nx.reshape s (Nx.arange Nx.float32 0 (Array.fold_left ( * ) 1 s) 1)

(* [y] is of [h]'s shape, and each of its arrays holds the window of [h], its
   twin on the host, that [y]'s placement gives the array's device. *)
let holds_own h y =
  let s = Nx.shape h in
  equal (array int) ~msg:"shape" s (Nx.shape y);
  let xs = Nx.to_array h in
  let pieces = Nx.Prim.pieces (Nx.placement y) s in
  let arrays = Iarray.to_array (Nx.Repr.shards ~by:"test" y) in
  equal int ~msg:"one array per device" (Array.length pieces)
    (Array.length arrays);
  Array.iteri
    (fun j (_, w) ->
      let b = Array.map (fun (r : M.range) -> (r.start, r.count)) w in
      equal (list float_exact) ~msg:"its window" (expected xs s b)
        (Array.to_list (elements arrays.(j))))
    pieces

(* A cut of a batch axis: over two devices, four, or one mesh axis of
   four. *)
type batch_cut = Over_two | Over_four | Over_mesh_axis

let pp_batch_cut ppf c =
  Format.pp_print_string ppf
    (match c with
    | Over_two -> "split over two"
    | Over_four -> "split over four"
    | Over_mesh_axis -> "cut over a mesh axis of four")

let cut_at c b =
  match c with
  | Over_two -> `Two (Mem2.split ~axis:b)
  | Over_four -> `Four (Mem.split ~axis:b)
  | Over_mesh_axis -> `Four (on_mem (Major b))

(* A slice's entries: [A], [I i] and [N]. *)
type entry = Whole_axis | Index of int | New_axis

(* Operations that state the axes of one element they add or drop. *)
type stated =
  | Get of int
  | Squeeze of int
  | Unsqueeze of int
  | Sliced of entry list

let pp_index ppf = function
  | Whole_axis -> Format.pp_print_string ppf "A"
  | Index i -> Format.fprintf ppf "I %d" i
  | New_axis -> Format.pp_print_string ppf "N"

let pp_stated ppf = function
  | Get i -> Format.fprintf ppf "get [%d]" i
  | Squeeze a -> Format.fprintf ppf "squeeze [%d]" a
  | Unsqueeze a -> Format.fprintf ppf "unsqueeze [%d]" a
  | Sliced l ->
      Format.fprintf ppf "slice [%a]"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
           pp_index)
        l

let stated op x =
  match op with
  | Get i -> Nx.get [ i ] x
  | Squeeze a -> Nx.squeeze ~axes:[ a ] x
  | Unsqueeze a -> Nx.unsqueeze ~axes:[ a ] x
  | Sliced l ->
      let index = function
        | Whole_axis -> Nx.A
        | Index i -> Nx.I i
        | New_axis -> Nx.N
      in
      Nx.slice (List.map index l) x

(* The axis that [op], over a value of rank [r], makes of its axis [b], which
   it keeps: by the axes it states. *)
let image op r b =
  match op with
  | Get _ -> b - 1
  | Squeeze a -> if a < b then b - 1 else b
  | Unsqueeze a ->
      let a = if a < 0 then a + r + 1 else a in
      if a <= b then b + 1 else b
  | Sliced l ->
      (* Each entry before [b]'s takes an axis, [N] none; [I] drops it. *)
      let rec go l axis b' =
        match l with
        | _ when axis = b -> b'
        | Index _ :: l -> go l (axis + 1) b'
        | New_axis :: l -> go l axis (b' + 1)
        | Whole_axis :: l -> go l (axis + 1) (b' + 1)
        | [] -> b' + (b - axis)
      in
      go l 0 0

(* A shape of rank 1 to 3 beside a batch axis [b] of [n] elements, each
   other of one to three, with an operation that keeps [b]. *)
let stated_case =
  let open Gen in
  (let* rank = int_range 1 3 in
   let* others =
     array ~size:(constant rank)
       (frequency [ (3, constant 1); (1, constant 2); (1, constant 3) ])
   in
   let* b = int_range 0 rank in
   let shape n =
     Array.init (rank + 1) (fun i ->
         if i < b then others.(i) else if i = b then n else others.(i - 1))
   in
   let s1 = shape 1 in
   let units =
     List.filter
       (fun a -> a <> b && s1.(a) = 1)
       (List.init (rank + 1) Fun.id)
   in
   let get = map (fun i -> Get i) (int_range 0 (s1.(0) - 1)) in
   let squeeze = map (fun a -> Squeeze a) (of_list units) in
   let ops =
     [ (2, map (fun a -> Unsqueeze a) (int_range (-1) (rank + 1))) ]
     @ (if b > 0 then [ (2, get) ] else [])
     @ (if units = [] then [] else [ (2, squeeze) ])
     @
     if b = 0 then []
     else
       (* For each axis before [b], whole or one position, a new axis before
          it or not. *)
       let entry a =
         let+ e =
           frequency
             [
               (1, constant Whole_axis);
               (1, map (fun i -> Index i) (int_range 0 (s1.(a) - 1)));
             ]
         and+ added = frequency [ (2, constant false); (1, constant true) ] in
         if added then [ New_axis; e ] else [ e ]
       in
       let rec entries a =
         if a = b then constant []
         else
           let+ e = entry a and+ rest = entries (a + 1) in
           e @ rest
       in
       [ (2, map (fun l -> Sliced l) (entries 0)) ]
   in
   let* op = frequency ops in
   let+ c = of_list [ Over_two; Over_four; Over_mesh_axis ] in
   (others, b, op, c))
  |> with_pp (fun ppf (others, b, op, c) ->
         Format.fprintf ppf "%a of %a with batch axis %d, %a" pp_stated op
           pp_ints others b pp_batch_cut c)

(* A kept axis's cut lands on the axis the operation's stated map makes of
   it, over the same grid axes, at a batch of one, two or three. *)
let law_stated (others, b, op, c) =
  let rank = Array.length others in
  let shape n =
    Array.init (rank + 1) (fun i ->
        if i < b then others.(i) else if i = b then n else others.(i - 1))
  in
  let b' = image op (rank + 1) b in
  cover "a batch of one beside another axis of one element"
    (Array.mem 1 others);
  cover "a batch of one beside none" (not (Array.mem 1 others));
  cover "get" (match op with Get _ -> true | _ -> false);
  cover "squeeze" (match op with Squeeze _ -> true | _ -> false);
  cover "unsqueeze" (match op with Unsqueeze _ -> true | _ -> false);
  cover "a slice of I and N"
    (match op with
    | Sliced l -> List.exists (function Whole_axis -> false | _ -> true) l
    | _ -> false);
  List.iter
    (fun n ->
      let s = shape n in
      let h = stated op (iota s) in
      let msg = Printf.sprintf "a batch of %d" n in
      match cut_at c b with
      | `Two p ->
          let y = stated op (Nx.place p (iota s)) in
          equal ~msg (placement ()) (Mem2.split ~axis:b') (Nx.placement y);
          holds_own h y
      | `Four p ->
          let y = stated op (Nx.place p (iota s)) in
          let want =
            match c with
            | Over_mesh_axis -> on_mem (Major b')
            | Over_two | Over_four -> Mem.split ~axis:b'
          in
          equal ~msg (placement ()) want (Nx.placement y);
          holds_own h y)
    [ 1; 2; 3 ]

(* Folds after a stated move. *)
type fold = Sum of int | Mean of int | Added

let pp_fold ppf = function
  | Sum a -> Format.fprintf ppf "sum ~axes:[%d]" a
  | Mean a -> Format.fprintf ppf "mean ~axes:[%d]" a
  | Added -> Format.pp_print_string ppf "add a value on every device"

type moved = Unsqueezed of int | Row of int

let pp_moved ppf = function
  | Unsqueezed a -> Format.fprintf ppf "unsqueeze [%d] of [n; f] split 0" a
  | Row t -> Format.fprintf ppf "get [%d] of [3; n; f] split 1" t

(* [mv] then [f] of a batch of [n], [at a] placing a host value cut along
   axis [a], [on] placing one whole on every device. *)
let folded mv f ~at ~on n w =
  let y =
    match mv with
    | Unsqueezed a -> Nx.unsqueeze ~axes:[ a ] (at 0 (iota [| n; w |]))
    | Row t -> Nx.get [ t ] (at 1 (iota [| 3; n; w |]))
  in
  match f with
  | Sum a -> Nx.sum ~axes:[ a ] y
  | Mean a -> Nx.mean ~axes:[ a ] y
  | Added -> Nx.add y (on (iota (Nx.shape y)))

let fold_case =
  let open Gen in
  (let* mv =
     one_of
       [
         map (fun a -> Unsqueezed a) (int_range 0 2);
         map (fun t -> Row t) (int_range 0 2);
       ]
   in
   let rank = match mv with Unsqueezed _ -> 3 | Row _ -> 2 in
   let axis = int_range 0 (rank - 1) in
   let* f =
     one_of
       [ map (fun a -> Sum a) axis; map (fun a -> Mean a) axis; constant Added ]
   in
   let+ w = int_range 1 4 in
   (mv, f, w))
  |> with_pp (fun ppf (mv, f, w) ->
         Format.fprintf ppf "%a, then %a, f = %d" pp_moved mv pp_fold f w)

(* A fold after a stated move lies where it lies at a batch of two, and
   gives the host's elements. *)
let law_folded (mv, f, w) =
  let batch =
    match mv with Unsqueezed a -> if a = 0 then 1 else 0 | Row _ -> 0
  in
  let along p = match f with Sum a | Mean a -> p a | Added -> false in
  cover "a fold along the batch's axis" (along (fun a -> a = batch));
  cover "a fold along another axis" (along (fun a -> a <> batch));
  cover "a sum beside a value on every device" (f = Added);
  let run n =
    let h = folded mv f ~at:(fun _ x -> x) ~on:Fun.id n w in
    let y =
      folded mv f
        ~at:(fun a x -> Nx.place (Mem.split ~axis:a) x)
        ~on:(Nx.place Mem.on) n w
    in
    holds_own h y;
    Nx.placement y
  in
  equal (placement ()) ~msg:"where a batch of one lies" (run 2) (run 1)

(* Rearrangements that keep a batch name [b] as an axis of its own, each
   with its operand's shape at a batch of [n] beside features of [f]. *)
let rearranged =
  [
    ("b f -> 1 b f", [], fun n f -> [| n; f |]);
    ("b f -> f b", [], fun n f -> [| n; f |]);
    ("b f -> b 1 f", [], fun n f -> [| n; f |]);
    ("b 1 f -> b f", [], fun n f -> [| n; 1; f |]);
    ("1 b f -> b f 1", [], fun n f -> [| 1; n; f |]);
    ("(h d) b -> h d b", [ ("h", 1) ], fun n f -> [| f; n |]);
    ("b (h d) -> b h d", [ ("h", 1) ], fun n f -> [| n; f |]);
    ("b h d -> b (h d)", [], fun n f -> [| n; 1; f |]);
    ("b ... -> ... b", [], fun n f -> [| n; f; 1 |]);
    ("(b c) f -> b c f", [ ("c", 1) ], fun n f -> [| n; f |]);
    ("b c f -> (b c) f", [], fun n f -> [| n; 1; f |]);
  ]

let rearranged_case =
  let open Gen in
  (let* p, sizes, shape = of_list rearranged in
   let* f = of_list [ 1; 4 ] in
   let+ cut = int_range 0 (Array.length (shape 1 f) - 1) in
   (p, sizes, shape, f, cut))
  |> with_pp (fun ppf (p, _, shape, f, cut) ->
         Format.fprintf ppf "%S of %a split %d" p pp_ints (shape 1 f) cut)

(* A rearrangement of a value cut along any axis lies at a batch of one as at a
   batch of two, or raises at both, and lies there at a batch of none: each name
   keeps its cut on its axis, a literal's cut is read whole. *)
let law_rearranged (p, sizes, shape, f, cut) =
  let pattern = Nx.Pattern.v p in
  cover "a feature axis of one element" (f = 1);
  let run n =
    let s = shape n f in
    let h = Nx.rearrange ~sizes pattern (iota s) in
    let x = Nx.place (Mem.split ~axis:cut) (iota s) in
    match Nx.rearrange ~sizes pattern x with
    | y ->
        holds_own h y;
        Some (Nx.placement y)
    | exception Invalid_argument _ -> None
  in
  let two = run 2 and one = run 1 and none = run 0 in
  cover "both lie" (two <> None);
  cover "both raise" (two = None);
  match (two, one) with
  | Some two, Some one ->
      equal (placement ()) ~msg:"where a batch of one lies" two one;
      equal
        (option (placement ()))
        ~msg:"where a batch of none lies" (Some two) none
  | None, None -> ()
  | Some _, None -> fail "a batch of one raises where a batch of two lies"
  | None, Some _ -> fail "a batch of one lies where a batch of two raises"

(* Operations that keep or drop axes of one element by a stated map within
   nx: keepdims, the norms, meshgrid. [run at n] runs one over a batch of
   [n], [at a] placing a host value cut along [a], or whole on every device
   where [a < 0]; the result lies cut along [lies_along]. *)
type internal = {
  label : string;
  run :
    'd.
    (int ->
    (float, A.Dtype.float32_elt, Nx.host) Nx.t ->
    (float, A.Dtype.float32_elt, 'd) Nx.t) ->
    int ->
    (float, A.Dtype.float32_elt, 'd) Nx.t;
  lies_along : int;
}

let internal_maps =
  let mean_keep s a =
    {
      label =
        Format.asprintf "mean ~axes:[0] ~keepdims:true of %a split %d" pp_ints
          (s 1) a;
      run =
        (fun at n -> Nx.mean ~axes:[ 0 ] ~keepdims:true (at a (iota (s n))));
      lies_along = a;
    }
  in
  [
    mean_keep (fun n -> [| 3; n; 1 |]) 2;
    mean_keep (fun n -> [| 3; n; 4 |]) 1;
    {
      label = "argmax ~axis:0 ~keepdims:true of [3; n; 1] split 1";
      run =
        (fun at n ->
          Nx.cast Nx.float32
            (Nx.argmax ~axis:0 ~keepdims:true (at 1 (iota [| 3; n; 1 |]))));
      lies_along = 1;
    };
    {
      label = "vector_norm ~axes:[0] of [3; n; 1] split 1";
      run =
        (fun at n ->
          Nx.vector_norm Nx.float32 ~axes:[ 0 ] (at 1 (iota [| 3; n; 1 |])));
      lies_along = 0;
    };
    {
      label = "matrix_norm of [n; 2; 2] split 0";
      run = (fun at n -> Nx.matrix_norm Nx.float32 (at 0 (iota [| n; 2; 2 |])));
      lies_along = 0;
    };
    {
      label = "meshgrid's first grid of [n] split 0 and [3]";
      run =
        (fun at n ->
          List.hd
            (Nx.meshgrid ~indexing:`Ij
               [ at 0 (iota [| n |]); at (-1) (iota [| 3 |]) ]));
      lies_along = 0;
    };
  ]

let law_internal c =
  List.iter
    (fun n ->
      let h = c.run (fun _ x -> x) n in
      let at a x =
        if a < 0 then Nx.place Mem.on x else Nx.place (Mem.split ~axis:a) x
      in
      let y = c.run at n in
      equal (placement ())
        ~msg:(Printf.sprintf "a batch of %d" n)
        (Mem.split ~axis:c.lies_along) (Nx.placement y);
      holds_own h y)
    [ 2; 1 ]

(* A shape of extents [0], [1] and [2], the axes [a] to [b] to merge, at least
   one axis left, and an axis [c] they leave. *)
let flatten_case =
  let open Gen in
  (let* rank = int_range 2 4 in
   let* s =
     array ~size:(constant rank)
       (frequency [ (1, constant 0); (2, constant 1); (2, constant 2) ])
   in
   let* a = int_range 0 (rank - 1) in
   let* b = int_range a (rank - 1) in
   let b = if a = 0 && b = rank - 1 then b - 1 else b in
   let left = List.filter (fun i -> i < a || i > b) (List.init rank Fun.id) in
   let+ c = of_list left in
   (s, a, b, c))
  |> with_pp (fun ppf (s, a, b, c) ->
      Format.fprintf ppf "%d to %d of %a split %d" a b pp_ints s c)

(* Each axis flatten does not merge keeps its cut on the axis it becomes. *)
let law_flatten (s, a, b, c) =
  let rank = Array.length s in
  cover "no element" (Array.mem 0 s);
  cover "an axis of one element ends the merged ones before another"
    (b + 1 < rank && s.(b) = 1 && s.(b + 1) = 1);
  cover "a cut before the merged axes" (c < a);
  cover "a cut after them" (c > b);
  let c' = if c < a then c else c - (b - a) in
  let y =
    Nx.flatten ~start_dim:a ~end_dim:b (Nx.place (Mem.split ~axis:c) (iota s))
  in
  equal (placement ()) (Mem.split ~axis:c') (Nx.placement y);
  holds_own (Nx.flatten ~start_dim:a ~end_dim:b (iota s)) y

type stretch = Tile of int array | Repeat of int * int

let pp_stretch ppf = function
  | Tile reps -> Format.fprintf ppf "tile %a" pp_ints reps
  | Repeat (axis, n) -> Format.fprintf ppf "repeat ~axis:%d %d" axis n

(* A shape of extents [0] to [3], an axis [c] to cut, and a tile or repeat that
   leaves [c] as it is: a tile may add a leading axis. *)
let stretch_case =
  let open Gen in
  (let* rank = int_range 2 3 in
   let* s = array ~size:(constant rank) (int_range 0 3) in
   let* c = int_range 0 (rank - 1) in
   let count = of_list [ 0; 2; 2; 3 ] in
   let tile =
     let* lead = bool in
     let+ reps = array ~size:(constant (rank + if lead then 1 else 0)) count in
     let kept = Array.length reps - rank + c in
     Tile (Array.mapi (fun i n -> if i = kept then 1 else n) reps)
   in
   let repeat =
     let* axis = of_list (List.filter (( <> ) c) (List.init rank Fun.id)) in
     let+ n = count in
     Repeat (axis, n)
   in
   let+ op = one_of [ tile; repeat ] in
   (s, c, op))
  |> with_pp (fun ppf (s, c, op) ->
      Format.fprintf ppf "%a of %a split %d" pp_stretch op pp_ints s c)

(* Each axis tile and repeat do not repeat keeps its cut on the axis it
   becomes. *)
let law_stretch (s, c, op) =
  let stretched (type d) (x : (float, Nx.float32_elt, d) Nx.t) =
    match op with
    | Tile reps -> Nx.tile reps x
    | Repeat (axis, n) -> Nx.repeat ~axis n x
  in
  let c' =
    match op with
    | Tile reps -> c + Array.length reps - Array.length s
    | Repeat _ -> c
  in
  let before = Array.exists (( = ) 0) (Array.sub s 0 c) in
  cover "tile" (match op with Tile _ -> true | Repeat _ -> false);
  cover "repeat" (match op with Repeat _ -> true | Tile _ -> false);
  cover "an axis of no element before the cut" before;
  cover "a count of 0"
    (match op with Tile r -> Array.mem 0 r | Repeat (_, n) -> n = 0);
  let y = stretched (Nx.place (Mem.split ~axis:c) (iota s)) in
  equal (placement ()) (Mem.split ~axis:c') (Nx.placement y);
  holds_own (stretched (iota s)) y

let units =
  group "axes of one element"
    [
      prop ~count:300 "a kept axis's cut lands where the stated map puts it"
        stated_case law_stated;
      (* The review's probe: sum ~axes:[1] (unsqueeze ~axes:[0] x) of [1; 4]
         split 0 sums along the batch, so it lies on every device, as at
         [2; 4]. *)
      prop
        ~examples:[ (Unsqueezed 0, Sum 1, 4); (Unsqueezed 0, Sum 0, 4) ]
        "a fold after a stated move lies as at a batch of two" fold_case
        law_folded;
      (* Squeezing or indexing the cut axis reads it whole, as a get along a
         cut axis of two elements does. *)
      cases "dropping the cut axis raises, as a get along a cut axis does"
        ~id:(fun (name, _, _, _) -> name)
        [
          ("squeeze [0] of [1; 1; 4]", "Nx.squeeze", [| 1; 1; 4 |], `Squeeze);
          ("get [0] of [1; 1; 4]", "Nx.get", [| 1; 1; 4 |], `Get);
          ("get [0] of [2; 1; 4]", "Nx.get", [| 2; 1; 4 |], `Get);
        ]
        (fun (_, by, s, op) ->
          let x = Nx.place (Mem.split ~axis:0) (iota s) in
          raises
            (Invalid_argument
               (by
              ^ ": operand 0 lies at split ~axis:0 [m0; m1; m2; m3] and is \
                 read at on [m0; m1; m2; m3]; Nx.place (Placement.on s) x"))
            (fun () ->
              match op with
              | `Squeeze -> Nx.squeeze ~axes:[ 0 ] x
              | `Get -> Nx.get [ 0 ] x));
      (* A plain reshape states no map: it pairs axes of one element front to
         back, and regroups a cut axis only in tiles that divide both
         extents, at a batch of one as at three over two devices. *)
      cases "keepdims, the norms and meshgrid keep a batch's cut on its axis"
        ~id:(fun c -> c.label) internal_maps law_internal;
      prop "a rearrangement lies at a batch of one as at a batch of two"
        rearranged_case law_rearranged;
      test "a rearrangement that changes nothing keeps a group's cut" (fun () ->
          let x = Nx.place (Mem.split ~axis:0) (iota [| 6; 2 |]) in
          let p = Nx.Pattern.v "(h d) b -> (h d) b" in
          let y = Nx.rearrange ~sizes:[ ("h", 3) ] p x in
          equal (placement ()) (Mem.split ~axis:0) (Nx.placement y);
          holds_own (iota [| 6; 2 |]) y);
      test "a reshape pairs axes of one element front to back" (fun () ->
          let x = Nx.place (Mem.split ~axis:0) (iota [| 1; 8 |]) in
          let y = Nx.reshape [| 1; 1; 8 |] x in
          equal (placement ()) (Mem.split ~axis:0) (Nx.placement y);
          holds_own (iota [| 1; 1; 8 |]) y;
          let z = Nx.flatten ~end_dim:1 y in
          equal (placement ()) (Mem.split ~axis:0) (Nx.placement z);
          holds_own (iota [| 1; 8 |]) z);
      test "a rearrangement of no element keeps a name's cut on its axis"
        (fun () ->
          let empty s a =
            Nx.place (Mem.split ~axis:a) (Nx.zeros Nx.float32 s)
          in
          let y =
            Nx.rearrange
              (Nx.Pattern.v "a b c -> (a b) c")
              (empty [| 0; 0; 0 |] 2)
          in
          equal (placement ()) (Mem.split ~axis:1) (Nx.placement y);
          let z =
            Nx.einsum
              (Nx.Pattern.v "a b c a -> (a b) c")
              [ empty [| 0; 0; 0; 0 |] 2 ]
          in
          equal (placement ()) (Mem.split ~axis:1) (Nx.placement z));
      test "a mask over axes of no element keeps the cut of an axis after them"
        (fun () ->
          let x =
            Nx.place (Mem.split ~axis:2) (Nx.zeros Nx.float32 [| 0; 4; 4 |])
          in
          let m = Nx.place Mem.on (Nx.zeros Nx.bool [| 0; 4 |]) in
          let y = Nx.slice [ M m ] x in
          equal (placement ()) (Mem.split ~axis:1) (Nx.placement y);
          let v = Nx.place Mem.on (Nx.zeros Nx.float32 [| 4 |]) in
          let z = Nx.set [ M m ] v x in
          equal (placement ()) (Mem.split ~axis:2) (Nx.placement z));
      test "a reshape pairs the axes after one of no element front to back"
        (fun () ->
          let empty s a =
            Nx.place (Mem.split ~axis:a) (Nx.zeros Nx.float32 s)
          in
          let y = Nx.reshape [| 0; 0 |] (empty [| 0; 0; 0 |] 2) in
          equal (placement ()) Mem.on (Nx.placement y));
      prop ~count:300 "flatten keeps the cut of each axis it does not merge"
        flatten_case law_flatten;
      cases "flatten merges a cut axis as a reshape does"
        ~id:(fun (a, b, s, c, _) ->
          Format.asprintf "%d to %d of %a split %d" a b pp_ints s c)
        [
          (* Before an axis of no element, the merged axes regroup. *)
          (0, 1, [| 4; 2; 0 |], 0, 0);
          (* Merged axes of one element each become the first of them. *)
          (0, 1, [| 1; 1; 1; 4 |], 0, 0);
          (1, 2, [| 0; 1; 1; 4 |], 1, 1);
        ]
        (fun (a, b, s, c, c') ->
          let x = Nx.place (Mem.split ~axis:c) (iota s) in
          let y = Nx.flatten ~start_dim:a ~end_dim:b x in
          equal (placement ()) (Mem.split ~axis:c') (Nx.placement y);
          holds_own (Nx.flatten ~start_dim:a ~end_dim:b (iota s)) y);
      prop ~count:300
        "tile and repeat keep the cut of each axis they do not repeat"
        stretch_case law_stretch;
      cases "a reshape that regroups a cut axis in tiles that do not divide it \
             raises"
        ~id:(fun (s, s', _) -> Format.asprintf "%a to %a" pp_ints s pp_ints s')
        [
          ([| 1; 4 |], [| 4 |], `Four);
          ([| 1; 3 |], [| 3 |], `Two);
          ([| 3; 2 |], [| 6 |], `Two);
        ]
        (fun (s, s', set) ->
          let devices =
            match set with `Four -> "m0; m1; m2; m3" | `Two -> "m0; m1"
          in
          let raised by =
            Printf.sprintf
              "%s: operand 0 lies at split ~axis:0 [%s] and is read at on \
               [%s]; Nx.place (Placement.on s) x"
              by devices devices
          in
          let check p =
            let x = Nx.place p (iota s) in
            raises
              (Invalid_argument (raised "Nx.reshape"))
              (fun () -> Nx.reshape s' x);
            raises
              (Invalid_argument (raised "Nx.flatten"))
              (fun () -> Nx.flatten x)
          in
          match set with
          | `Four -> check (Mem.split ~axis:0)
          | `Two -> check (Mem2.split ~axis:0));
    ]

(* Operations over a cut axis of one element. Inside an operation that adds or
   drops axes of one element around it, the cut stays on the axis it becomes
   (Shapes: "a movement keeps the cut of an axis it keeps in order"; Routing: "a
   cut of an axis that becomes a result axis cuts that axis"): each row lies,
   and holds, as at a batch of two. Values count from 1, so every element is
   nonzero, and the sums are exact in float32. *)

type kept = {
  name : string;
  compute :
    'd.
    (int ->
    (float, A.Dtype.float32_elt, Nx.host) Nx.t ->
    (float, A.Dtype.float32_elt, 'd) Nx.t) ->
    int ->
    (float, A.Dtype.float32_elt, 'd) Nx.t;
  along : int option;  (** The result's cut axis; [None] for a closed sum. *)
}

(* The host value of [s] counting from [1] in C order. *)
let counting s = Nx.add_s (iota s) 1.

(* Positions [i mod d] of shape [s], placed by [at] along [a]. *)
let positions at a s d =
  let n = Array.fold_left ( * ) 1 s in
  let p =
    Nx.create Nx.float32 s (Array.init n (fun i -> Float.of_int (i mod d)))
  in
  Nx.cast Nx.int64 (at a p)

let kept_rows =
  let whole = -1 in
  [
    {
      name = "tile [|1; 1; 1|] of [n; 4] split 0";
      along = Some 1;
      compute = (fun at n -> Nx.tile [| 1; 1; 1 |] (at 0 (counting [| n; 4 |])));
    };
    {
      name = "tile [|2; 1; 1|] of [n; 4] split 0";
      along = Some 1;
      compute = (fun at n -> Nx.tile [| 2; 1; 1 |] (at 0 (counting [| n; 4 |])));
    };
    {
      name = "tile [|2; 2; 1; 1|] of [1; 1; n; 4] split 2";
      along = Some 2;
      compute =
        (fun at n ->
          Nx.tile [| 2; 2; 1; 1 |] (at 2 (counting [| 1; 1; n; 4 |])));
    };
    {
      name = "tile [|2; 1|] of [1; n] split 1";
      along = Some 1;
      compute = (fun at n -> Nx.tile [| 2; 1 |] (at 1 (counting [| 1; n |])));
    };
    {
      name = "repeat ~axis:0 2 of [3; n] split 1";
      along = Some 1;
      compute = (fun at n -> Nx.repeat ~axis:0 2 (at 1 (counting [| 3; n |])));
    };
    {
      name = "repeat ~axis:0 2 of [1; n; 4] split 1";
      along = Some 1;
      compute =
        (fun at n -> Nx.repeat ~axis:0 2 (at 1 (counting [| 1; n; 4 |])));
    };
    {
      name = "take ~axis:0 by a 0-d p of [2; n; 4] split 1";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.take ~axis:0
            (positions at whole [||] 2)
            (at 1 (counting [| 2; n; 4 |])));
    };
    {
      name = "take ~axis:0 by p [2; 1] of [3; n; 4] split 1";
      along = Some 2;
      compute =
        (fun at n ->
          Nx.take ~axis:0
            (positions at whole [| 2; 1 |] 3)
            (at 1 (counting [| 3; n; 4 |])));
    };
    {
      name = "take ~axis:1 by p [1] of [n; 4] split 0";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.take ~axis:1
            (positions at whole [| 1 |] 4)
            (at 0 (counting [| n; 4 |])));
    };
    {
      name = "take ~axis:1 by p [1; 2] of [n; 4] split 0";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.take ~axis:1
            (positions at whole [| 1; 2 |] 4)
            (at 0 (counting [| n; 4 |])));
    };
    {
      name = "take ~axis:1 of [3; 4] by p [n; 2] split 0";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.take ~axis:1
            (positions at 0 [| n; 2 |] 4)
            (at whole (counting [| 3; 4 |])));
    };
    {
      name = "take ~axis:0 of [3; 1; 4] by p [2; n] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.take ~axis:0
            (positions at 1 [| 2; n |] 3)
            (at whole (counting [| 3; 1; 4 |])));
    };
    {
      name = "take ~axis:0 of [3; 4] by p [1; n] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.take ~axis:0
            (positions at 1 [| 1; n |] 3)
            (at whole (counting [| 3; 4 |])));
    };
    {
      name = "slice [T p] by p [2; 1] of [3; n; 4] split 1";
      along = Some 2;
      compute =
        (fun at n ->
          Nx.slice
            [ T (positions at whole [| 2; 1 |] 3) ]
            (at 1 (counting [| 3; n; 4 |])));
    };
    {
      name = "slice [M m] by a 0-d true m of [n; 4] split 0";
      along = Some 1;
      compute =
        (fun at n ->
          let m = Nx.greater_s (at whole (counting [||])) 0. in
          Nx.slice [ M m ] (at 0 (counting [| n; 4 |])));
    };
    {
      name = "set [I 0] of [2; n; 4] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          let x = at 1 (counting [| 2; n; 4 |]) in
          Nx.set [ I 0 ] (Nx.mul_s (Nx.get [ 1 ] x) 2.) x);
    };
    {
      name = "set [T p] by a 0-d p of [2; n; 4] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          let x = at 1 (counting [| 2; n; 4 |]) in
          Nx.set
            [ T (positions at whole [||] 2) ]
            (Nx.mul_s (Nx.get [ 1 ] x) 2.)
            x);
    };
    {
      name = "set [M m] by a 0-d true m of [n; 4] split 0";
      along = Some 0;
      compute =
        (fun at n ->
          let m = Nx.greater_s (at whole (counting [||])) 0. in
          let x = at 0 (counting [| n; 4 |]) in
          Nx.set [ M m ] (Nx.mul_s (Nx.slice [ M m ] x) 2.) x);
    };
    {
      name = "outer of [3] and [n] split 0";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.outer (at whole (counting [| 3 |])) (at 0 (counting [| n |])));
    };
    {
      name = "kron of [1; n; 3] split 1 and [2; 1; 1]";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.kron
            (at 1 (counting [| 1; n; 3 |]))
            (at whole (counting [| 2; 1; 1 |])));
    };
    {
      name = "kron of [n; 3] split 0 and [1; 1]";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.kron (at 0 (counting [| n; 3 |])) (at whole (counting [| 1; 1 |])));
    };
    {
      name = "unravel_index of [n; 3] split 0 in [2; 3]";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.cast Nx.float32
            (List.hd
               (Nx.unravel_index (positions at 0 [| n; 3 |] 6) [| 2; 3 |])));
    };
    {
      name = "pad [|(1, 1); (0, 0)|] of [0; n] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.pad [| (1, 1); (0, 0) |] 0. (at 1 (counting [| 0; n |])));
    };
    {
      name = "correlate of [n; 4] split 0 by a kernel [1; 2]";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.correlate
            (at 0 (counting [| n; 4 |]))
            (at whole (counting [| 1; 2 |])));
    };
    {
      name = "contract \"i j, 1 j -> i\" of [2; n] and [1; n] split 1";
      along = None;
      compute =
        (fun at n ->
          Nx.contract Nx.float32
            (Nx.Pattern.v "i j, 1 j -> i | j")
            (at whole (counting [| 2; n |]))
            (at 1 (counting [| 1; n |])));
    };
    {
      name = "contract \"i, i j -> 1 j\" of [3] and [3; n] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.contract Nx.float32
            (Nx.Pattern.v "i, i j -> 1 j | i")
            (at whole (counting [| 3 |]))
            (at 1 (counting [| 3; n |])));
    };
    {
      name = "einsum \"i, i j -> 1 j\" of [3] and [3; n] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.einsum
            (Nx.Pattern.v "i, i j -> 1 j | i")
            [ at whole (counting [| 3 |]); at 1 (counting [| 3; n |]) ]);
    };
    {
      name = "matmul_segments by ids [2; 1] of w [3; 4; n] split 2";
      along = Some 2;
      compute =
        (fun at n ->
          Nx.matmul_segments
            (positions at whole [| 2; 1 |] 3)
            (at whole (counting [| 2; 1; 4 |]))
            (at 2 (counting [| 3; 4; n |])));
    };
    {
      name = "gamma by a key batch [n; 3] split 0 of alpha [2; n; 3]";
      along = Some 1;
      compute =
        (fun at n ->
          let words =
            Nx.create Nx.float32 [| n; 3; 2 |]
              (Array.init (n * 6) (fun i -> Float.of_int (i + 1)))
          in
          let key = Nx.Rng.of_tensor (Nx.cast Nx.int32 (at 0 words)) in
          Nx.Rng.gamma ~key (at whole (counting [| 2; n; 3 |])));
    };
    {
      name = "sliding_window ~window:1 of [4 n] split 0";
      along = Some 0;
      compute =
        (fun at n -> Nx.sliding_window ~window:1 (at 0 (counting [| 4 * n |])));
    };
    {
      name = "conv of a tap of one over [1; 3 n; 2] split 1";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.conv
            (at 1 (counting [| 1; 3 * n; 2 |]))
            (at whole (counting [| 3; 1; 2 |])));
    };
    {
      name = "matmul of [1; n; 2; 3] split 1 by [4; n; 3; 5]";
      along = Some 1;
      compute =
        (fun at n ->
          Nx.matmul
            (at 1 (counting [| 1; n; 2; 3 |]))
            (at whole (counting [| 4; n; 3; 5 |])));
    };
    {
      name = "slice [T p] of [3; 4] by p [n; 2] split 0";
      along = Some 0;
      compute =
        (fun at n ->
          Nx.slice
            [ T (positions at 0 [| n; 2 |] 3) ]
            (at whole (counting [| 3; 4 |])));
    };
  ]

(* [c] at a batch of two and of one, on four devices: its result lies along
   [c.along] and holds the host's elements. *)
let law_kept c =
  List.iter
    (fun n ->
      let h = c.compute (fun _ x -> x) n in
      let at a x =
        if a < 0 then Nx.place Mem.on x else Nx.place (Mem.split ~axis:a) x
      in
      let msg = Printf.sprintf "a batch of %d" n in
      let y =
        match c.compute at n with
        | y -> y
        | exception Invalid_argument e -> failf "%s raises: %s" msg e
      in
      match c.along with
      | Some a ->
          equal (placement ()) ~msg (Mem.split ~axis:a) (Nx.placement y);
          holds_own h y
      | None ->
          equal (array float_exact) ~msg (Nx.to_array h)
            (Nx.to_array (Nx.place Nx.Host.on y)))
    [ 2; 1 ]

let kept_cuts =
  group "operations over an axis of one element"
    [
      cases "keep its cut on the axis it becomes, as at a batch of two"
        ~id:(fun c -> c.name)
        kept_rows law_kept;
      (* take's positions keep their axes at every rank. In a result of the
         greatest rank the operand's axis is read whole, so a cut along it
         raises, and a cut of the positions still goes to its axis. *)
      test
        "take of a result of the greatest rank raises over an operand cut \
         along the axis" (fun () ->
          let y = counting (Array.append [| 2 |] (Array.make 30 1)) in
          let p = positions (fun _ x -> x) 0 [| 2; 2 |] 2 in
          let y' = Nx.place (Mem.split ~axis:0) y in
          invalid ~by:"Nx.take" (fun () ->
              Nx.take ~axis:0 (Nx.place Mem.on p) y'));
      test
        "take of a result one below the greatest rank reads an operand cut \
         along the axis" (fun () ->
          let y = counting (Array.append [| 2 |] (Array.make 29 1)) in
          let p = positions (fun _ x -> x) 0 [| 2; 2 |] 2 in
          let want = Nx.to_array (Nx.take ~axis:0 p y) in
          let y' = Nx.place (Mem.split ~axis:0) y in
          let got = Nx.take ~axis:0 (Nx.place Mem.on p) y' in
          equal (array float_exact) want (Nx.to_array (Nx.place Nx.Host.on got)));
      test
        "take of a result of the greatest rank keeps its positions' cut along \
         an axis of one element" (fun () ->
          let y = counting (Array.append [| 2 |] (Array.make 30 1)) in
          let p = positions (fun _ x -> x) 0 [| 1; 2 |] 2 in
          let want = Nx.take ~axis:0 p y in
          let got =
            Nx.take ~axis:0 (Nx.place (Mem.split ~axis:0) p) (Nx.place Mem.on y)
          in
          equal (placement ()) (Mem.split ~axis:0) (Nx.placement got);
          holds_own want got);
      test
        "take of a 0-d position from an operand of the greatest rank raises \
         where it lies cut along the axis" (fun () ->
          let y = counting (Array.append [| 2 |] (Array.make 31 1)) in
          let p = positions (fun _ x -> x) 0 [||] 2 in
          let want = Nx.to_array (Nx.take ~axis:0 p y) in
          equal (array float_exact) want
            (Nx.to_array
               (Nx.place Nx.Host.on
                  (Nx.take ~axis:0 (Nx.place Mem.on p) (Nx.place Mem.on y))));
          invalid ~by:"Nx.take" (fun () ->
              Nx.take ~axis:0 (Nx.place Mem.on p)
                (Nx.place (Mem.split ~axis:0) y)));
      test "take of a result past the greatest rank raises naming the limit"
        (fun () ->
          let y = counting (Array.append [| 2 |] (Array.make 30 1)) in
          let p = positions (fun _ x -> x) 0 [| 1; 1; 2 |] 2 in
          raises
            (Invalid_argument
               (Printf.sprintf "Nx.take: shape [%s] has 33 axes, more than 32"
                  (String.concat "; "
                     (List.init 33 (fun i -> if i = 2 then "2" else "1")))))
            (fun () -> Nx.take ~axis:0 p y));
      (* A selection's gather of positions of two axes that would stack past the
         greatest rank over a cut axis reads them flattened, then spread: the
         selection computes. *)
      test
        "slice by positions of two axes and a dropped axis reads an operand of \
         31 axes cut along the positions' axis" (fun () ->
          let y = counting (Array.append [| 2; 3 |] (Array.make 29 1)) in
          let p = positions (fun _ x -> x) 0 [| 1; 2 |] 2 in
          let want = Nx.slice [ T p; I 0 ] y in
          let got =
            Nx.slice
              [ T (Nx.place Mem.on p); I 0 ]
              (Nx.place (Mem.split ~axis:0) y)
          in
          equal (array int) (Nx.shape want) (Nx.shape got);
          equal (array float_exact) (Nx.to_array want)
            (Nx.to_array (Nx.place Nx.Host.on got)));
      (* 29 axes of other extents and 4 of one element in both pass the greatest
         rank: the all-unit axes fold out. *)
      test "kron past the greatest rank raises over a cut axis of one element"
        (fun () ->
          let a = Array.init 32 (fun i -> if i <= 13 then 2 else 1) in
          let b =
            Array.init 32 (fun i ->
                if i = 0 || (i >= 14 && i <= 27) then 2 else 1)
          in
          let a = Nx.place (Mem.split ~axis:28) (counting a) in
          invalid ~by:"Nx.kron" (fun () ->
              Nx.kron a (Nx.place Mem.on (counting b))));
      (* A kernel's taps are summed against a window of x, an axis the window
         appends and reads whole, so a kernel cut along its taps cannot be read
         at the windows' cut: it raises, at a tap of one as of two. *)
      cases "a kernel cut along its taps raises, at a tap of one as of two"
        ~id:(fun (name, _, _) -> name)
        [
          ( "correlate of [2; 5] by a kernel [n; 3] split 0",
            "Nx.correlate",
            `Correlate );
          ( "conv ~groups:2 of [1; 2; 4; 2] by w [2; n; 3; 1] split 1",
            "Nx.conv",
            `Conv );
        ]
        (fun (_, by, op) ->
          List.iter
            (fun n ->
              let at a x = Nx.place (Mem.split ~axis:a) x in
              let on x = Nx.place Mem.on x in
              invalid ~by (fun () ->
                  match op with
                  | `Correlate ->
                      Nx.correlate
                        (on (counting [| 2; 5 |]))
                        (at 0 (counting [| n; 3 |]))
                  | `Conv ->
                      Nx.conv ~groups:2
                        (on (counting [| 1; 2; 4; 2 |]))
                        (at 1 (counting [| 2; n; 3; 1 |]))))
            [ 2; 1 ]);
      test "outer of an operand whose flatten merges a cut axis raises"
        (fun () ->
          let a = Nx.place (Mem.split ~axis:1) (counting [| 1; 1 |]) in
          invalid ~by:"Nx.outer" (fun () ->
              Nx.outer a (Nx.place Mem.on (counting [| 3 |]))));
    ]

(* Leading axes: a placement's cuts move up by one with an axis in front, and
   down without the first, whose cuts become copies. *)

let lead = function
  | (Host | One | On) as w -> w
  | Split a -> Split (a + 1)
  | Cuts (x, y) -> Cuts (x + 1, y + 1)
  | Major x -> Major (x + 1)
  | Minor x -> Minor (x + 1)

let unlead = function
  | (Host | One | On) as w -> w
  | Split 0 | Major 0 | Minor 0 | Cuts (0, 0) -> On
  | Split a -> Split (a - 1)
  | Cuts (0, y) -> Minor (y - 1)
  | Cuts (x, 0) -> Major (x - 1)
  | Cuts (x, y) -> Cuts (x - 1, y - 1)
  | Major x -> Major (x - 1)
  | Minor x -> Minor (x - 1)

let over_s4 = Gen.bind (Gen.int_range 1 3) where_of

let placed : S4.d Nx.Placement.t testable =
  Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal

let leading =
  group "leading axes"
    [
      prop "an axis in front moves each cut up by one" over_s4 (fun w ->
          cover "a cut" (split w);
          match w with
          | Host | One -> ()
          | _ ->
              equal placed (at (lead w))
                (Nx.Placement.with_leading_axis (at w)));
      prop "each device holds the new axis whole by its window" case
        (fun (s, l, w, _) ->
          cover "a cut" (split w);
          match w with
          | Host | One -> ()
          | _ ->
              let n = 2 in
              let s' = Array.append [| n |] s in
              let a = source l s' in
              let p = Nx.Placement.with_leading_axis (at w) in
              let x = Nx.place p (Nx.Repr.of_array Nx.Host.v a) in
              holds (A.to_array a) s' (lead w) (V x));
      prop "without the first axis its cuts become copies" over_s4 (fun w ->
          cover "a cut of the first axis"
            (match w with
            | Split 0 | Major 0 | Minor 0 | Cuts (0, _) | Cuts (_, 0) -> true
            | _ -> false);
          cover "a cut of another axis"
            (match w with
            | Split a | Major a | Minor a -> a > 0
            | Cuts (x, y) -> x > 0 || y > 0
            | Host | One | On -> false);
          match w with
          | Host | One -> ()
          | _ ->
              equal placed (at (unlead w))
                (Nx.Placement.without_leading_axis (at w)));
      test "a placement that cuts no axis is itself" (fun () ->
          let p = S4.on and q = One.on in
          let itself = "is the placement itself" in
          satisfies (placement ()) ~claim:itself (( == ) p)
            (Nx.Placement.with_leading_axis p);
          satisfies (placement ()) ~claim:itself (( == ) p)
            (Nx.Placement.without_leading_axis p);
          satisfies (placement ()) ~claim:itself (( == ) q)
            (Nx.Placement.with_leading_axis q);
          satisfies (placement ()) ~claim:itself (( == ) q)
            (Nx.Placement.without_leading_axis q));
      test "a cut of the last axis a layout has refuses an axis in front"
        (fun () ->
          let last = A.Layout.max_rank - 1 in
          equal placed ~msg:"the axis before it moves up" (S4.split ~axis:last)
            (Nx.Placement.with_leading_axis (S4.split ~axis:(last - 1)));
          invalid ~by:"Nx.Placement.with_leading_axis" (fun () ->
              Nx.Placement.with_leading_axis (S4.split ~axis:last)));
    ]

(* Devices that hold their work. A Polled device runs its queue only when the
   test runs it (Rig_support.Polled), so a placement that waited for a copy
   would have run its queue. The host addresses neither device's memory; one
   maps host memory and the other does not, so a copy into it stages through
   memory of its own. Each one's queue waits for the other's work, as a GPU's
   for a peer's of its driver, and holds the parts of every copy a case
   submits: a full queue makes a submit wait for its work. *)

module Polled = Rig_support.Polled

(* Each queue's capacity. A case's copies fit it while its source is at
   most 128 by 130 elements of 16 bytes, as [Nx_support.bits] and
   [Nx_support.large_bits] draw; a larger source fills a queue, and the
   placement then waits for its work. *)
let capacity = 1 lsl 16

type held_devices = { mapping : Rig.t; flat : Rig.t; queues : Polled.t list }

let held_devices =
  fixture (fun () ->
      let mapping, mapping_q =
        Polled.open_ ~capacity ~host_visible:false ~waits:true
          "nx-place-mapping"
      in
      let flat, flat_q =
        Polled.open_ ~capacity ~host_visible:false ~maps_host:false ~waits:true
          "nx-place-flat"
      in
      { mapping; flat; queues = [ mapping_q; flat_q ] })

(* Runs every queued copy. *)
let drain h =
  List.iter
    (fun q ->
      while Polled.run q > 0 do
        ()
      done)
    h.queues

type onto = Onto_map | Onto_flat | Onto_both | Onto_split of int

let pp_onto ppf = function
  | Onto_map -> Format.pp_print_string ppf "onto the mapping device"
  | Onto_flat -> Format.pp_print_string ppf "onto the flat device"
  | Onto_both -> Format.pp_print_string ppf "onto both"
  | Onto_split a -> Format.fprintf ppf "split %d onto both" a

(* Bits, 64 KiB or more one time in four, where they go, and where they come
   from: the host for [None], one time in three, a split of axis [a] over both
   devices for [Some a]. *)
let held_case =
  let open Gen in
  let onto =
    of_list ~pp:pp_onto
      [ Onto_map; Onto_flat; Onto_both; Onto_split 0; Onto_split 1 ]
  in
  let pp_from ppf = function
    | None -> Format.pp_print_string ppf "None"
    | Some a -> Format.fprintf ppf "Some %d" a
  in
  let from =
    frequency [ (1, constant None); (2, map Option.some (int_range 0 1)) ]
    |> with_pp pp_from
  in
  let bits = frequency [ (5, Nx_support.bits); (1, Nx_support.large_bits) ] in
  triple bits onto from

type held = H : ('v, 's, 'd) Nx.t -> held

(* A placement onto held devices returns with its copies queued and unrun,
   and once they have run, the value's bytes are the source's. *)
let law_held (Bits a, o, from) =
  (match (from, o) with
  | Some b, Onto_split a' -> assume (a' <> b)
  | _ -> ());
  let n = A.Layout.numel (A.layout a) in
  cover "from the host" (from = None);
  cover "from a split over both" (from <> None);
  cover "split onto both" (match o with Onto_split _ -> true | _ -> false);
  cover "a source of 64 KiB or more" (A.Dtype.bytes (A.dtype a) n >= 65536);
  cover "a strided source" (not (A.Layout.is_contiguous (A.layout a)));
  cover "no element" (n = 0);
  let h = held_devices () in
  let module Map = (val Nx.devices [ h.mapping ]) in
  let module Flat = (val Nx.devices [ h.flat ]) in
  let module Both = (val Nx.devices [ h.mapping; h.flat ]) in
  let x = Nx.Repr.of_array Nx.Host.v a in
  let check : type v s d. (v, s, d) Nx.t -> unit =
   fun x ->
    drain h;
    let ds = [| h.mapping; h.flat |] in
    let submitted = Array.map Rig.submitted ds in
    let signaled = Array.map Rig.signaled ds in
    let (H y) =
      match o with
      | Onto_map -> H (Nx.place Map.on x)
      | Onto_flat -> H (Nx.place Flat.on x)
      | Onto_both -> H (Nx.place Both.on x)
      | Onto_split a -> H (Nx.place (Both.split ~axis:a) x)
    in
    let queued = ref 0 in
    Array.iteri
      (fun i d ->
        let name = Rig.name d in
        equal int ~msg:(name ^ ": ran nothing") signaled.(i) (Rig.signaled d);
        if Rig.submitted d > submitted.(i) then
          less int ~msg:(name ^ ": signaled") ~than:(Rig.submitted d)
            (Rig.signaled d);
        queued := !queued + Rig.submitted d - submitted.(i))
      ds;
    (* From the host every element is copied; from the devices a window one
       already holds is a view. *)
    if n > 0 && from = None then
      at_least int ~msg:"copies queued" ~than:1 !queued;
    drain h;
    let back = Nx.place Nx.Host.on y in
    equal (array int) ~msg:"its bytes" (Nx_support.bytes a)
      (Nx_support.bytes (require_some (Nx.Repr.array ~by:"test" back)))
  in
  match from with
  | None -> check x
  | Some b -> check (Nx.place (Both.split ~axis:b) x)

(* Placing onto the host is a wait: it returns with the copies that brought
   the elements done, here a value of 64 KiB, whose host memory the mapping
   device copies into directly. *)
let test_onto_host_waits () =
  let h = held_devices () in
  let module Map = (val Nx.devices [ h.mapping ]) in
  let x =
    Nx.place Map.on (Nx.create Nx.float32 [| 16384 |] (Array.make 16384 1.))
  in
  drain h;
  let back = Nx.place Nx.Host.on x in
  equal int ~msg:"run" (Rig.submitted h.mapping) (Rig.signaled h.mapping);
  equal float_exact 1. (Nx.item [ 16383 ] back)

let held =
  group "held devices"
    [
      (* An empty source, a case in five drawn. *)
      prop
        ~examples:
          [
            ( Nx_support.Bits (A.of_array A.Dtype.Float32 [| 0; 3 |] [||]),
              Onto_split 0,
              None );
          ]
        "a placement onto held devices returns with its copies queued" held_case
        law_held;
      test "a placement onto the host returns with its copies done"
        test_onto_host_waits;
    ]

(* Sums *)

let by = "test_place"
let line = Nx.Mesh.v Mem.v [ ("x", 4) ]
let grid = Nx.Mesh.v Mem.v [ ("a", 2); ("b", 2) ]

(* The partial placements of Mem, the number of terms of a group, and the
   term each device holds: the terms of a group in row-major order over the
   summed mesh axes, device [d] at [(d / 2, d mod 2)] over [a] and [b]. *)
type sum = Line | Both | Over_a of int | Over_b

let pp_sum ppf = function
  | Line -> Format.pp_print_string ppf "line"
  | Both -> Format.pp_print_string ppf "a and b"
  | Over_a c -> Format.fprintf ppf "a, %d cut over b" c
  | Over_b -> Format.pp_print_string ppf "b"

let sum_at = function
  | Line -> Nx.Placement.partial line [ "x" ] []
  | Both -> Nx.Placement.partial grid [ "a"; "b" ] []
  | Over_a c -> Nx.Placement.partial grid [ "a" ] [ (c, [ "b" ]) ]
  | Over_b -> Nx.Placement.partial grid [ "b" ] []

let terms = function Line | Both -> 4 | Over_a _ | Over_b -> 2

let term_of w d =
  match w with Line | Both -> d | Over_a _ -> d / 2 | Over_b -> d mod 2

(* The placement each device of a group reduces its own window at: one axis
   cut over the summed mesh axes alone, every other cut kept. *)
let scatter_at w a =
  match w with
  | Line -> Nx.Placement.split ~axis:a Mem.v
  | Both -> Nx.Placement.mesh grid [ (a, [ "a"; "b" ]) ]
  | Over_a c -> Nx.Placement.mesh grid [ (a, [ "a" ]); (c, [ "b" ]) ]
  | Over_b -> Nx.Placement.mesh grid [ (a, [ "b" ]) ]

(* A dtype a sum may have, its addition as one of its kernels' [Add],
   equality of bits, any two NaNs alike, and whether an element is a NaN or
   holds a negative zero. *)
type summable =
  | K : {
      dt : ('v, 's) A.Dtype.t;
      add : 'v -> 'v -> 'v;
      nan : 'v -> bool;
      negative_zero : 'v -> bool;
      zero : 'v;  (** A negative zero where the dtype has one. *)
      specials : 'v list;
    }
      -> summable

let r32 x = Int32.float_of_bits (Int32.bits_of_float x)
let neg_zero x = x = 0. && Float.sign_bit x
let floats = [ -0.; 0.; 1.; -1.; Float.nan; Float.infinity; Float.neg_infinity ]

let kinds =
  [
    K
      {
        dt = A.Dtype.Float32;
        add = (fun a b -> r32 (a +. b));
        nan = Float.is_nan;
        negative_zero = neg_zero;
        zero = -0.;
        specials = floats;
      };
    K
      {
        dt = A.Dtype.Float64;
        add = ( +. );
        nan = Float.is_nan;
        negative_zero = neg_zero;
        zero = -0.;
        specials = floats;
      };
    K
      {
        (* Computed in float32, then rounded once into bfloat16. *)
        dt = A.Dtype.Bfloat16;
        add = (fun a b -> A.Dtype.of_float A.Dtype.Bfloat16 (r32 (a +. b)));
        nan = Float.is_nan;
        negative_zero = neg_zero;
        zero = -0.;
        specials = floats;
      };
    K
      {
        dt = A.Dtype.Float16;
        add = (fun a b -> A.Dtype.of_float A.Dtype.Float16 (r32 (a +. b)));
        nan = Float.is_nan;
        negative_zero = neg_zero;
        zero = -0.;
        specials = floats;
      };
    K
      {
        dt = A.Dtype.Complex64;
        add =
          (fun a b ->
            { Complex.re = r32 (a.re +. b.re); im = r32 (a.im +. b.im) });
        nan = (fun z -> Float.is_nan z.re || Float.is_nan z.im);
        negative_zero = (fun z -> neg_zero z.re || neg_zero z.im);
        zero = { Complex.re = -0.; im = -0. };
        specials =
          List.concat_map
            (fun re -> List.map (fun im -> { Complex.re; im }) floats)
            floats;
      };
    K
      {
        dt = A.Dtype.Int8;
        add = (fun a b -> ((a + b + 128) land 255) - 128);
        nan = (fun _ -> false);
        negative_zero = (fun _ -> false);
        zero = 0;
        specials = [ 0; 1; -1; 127; -128 ];
      };
  ]

let pp_kind ppf (K k) = Format.pp_print_string ppf (A.Dtype.name k.dt)

(* Values of [dt] at shape [s], from drawn bytes: every value of the format,
   NaNs, signed zeros and infinities among them. *)
let drawn (type v s) (dt : (v, s) A.Dtype.t) s : v array Gen.t =
  let open Gen in
  let n = Array.fold_left ( * ) 1 s in
  let+ data = string_of ~size:(constant (A.Dtype.bytes dt n)) char in
  A.to_array
    (A.v dt
       (A.Layout.contiguous (Iarray.of_array s))
       (Rig.Buffer.of_string (if data = "" then "\000" else data)))

let sum_shape =
  Gen.array ~size:(Gen.int_range 1 3)
    (Gen.frequency
       [ (1, Gen.constant 0); (1, Gen.constant 1); (4, Gen.int_range 2 5) ])

type summed =
  | Summed : {
      kind : summable;
      dt : ('v, 's) A.Dtype.t;
      add : 'v -> 'v -> 'v;
      nan : 'v -> bool;
      negative_zero : 'v -> bool;
      w : sum;
      shape : int array;
      terms : 'v array array;
    }
      -> summed

let summed_case =
  let open Gen in
  let* shape = sum_shape in
  let rank = Array.length shape in
  let* w =
    of_list ~pp:pp_sum
      ([ Line; Both; Over_b ] @ List.init rank (fun c -> Over_a c))
  in
  let* (K k as kind) = of_list ~pp:pp_kind kinds in
  let t = terms w and n = Array.fold_left ( * ) 1 shape in
  (* Each element's terms: drawn bits, values that break sums, or every
     term a negative zero. *)
  let one = frequency [ (1, of_list k.specials); (1, map (fun a -> a.(0)) (drawn k.dt [| 1 |])) ] in
  let column =
    frequency
      [ (1, constant (Array.make t k.zero)); (5, array ~size:(constant t) one) ]
  in
  let+ columns = array ~size:(constant n) column in
  let terms = Array.init t (fun j -> Array.map (fun c -> c.(j)) columns) in
  Summed
    {
      kind;
      dt = k.dt;
      add = k.add;
      nan = k.nan;
      negative_zero = k.negative_zero;
      w;
      shape;
      terms;
    }

let pp_summed ppf (Summed c) =
  Format.fprintf ppf "%a [%s] over %a" pp_kind c.kind
    (String.concat "; " (Array.to_list (Array.map string_of_int c.shape)))
    pp_sum c.w

let summed_case = Gen.with_pp pp_summed summed_case

(* The value at the partial [at w] whose term [k] is [terms.(k)]. *)
let partial_value (type v s) w (dt : (v, s) A.Dtype.t) shape
    (terms : v array array) =
  let p = sum_at w in
  let pieces = Nx.Prim.pieces p shape in
  let array j =
    let here, win = pieces.(j) in
    let whole =
      Nx.Repr.of_array Nx.Host.v
        (A.of_array dt (Iarray.of_array shape) terms.(term_of w j))
    in
    let piece = Nx.Prim.eval ~by (Move (Slice (Iarray.of_array win), whole)) in
    require_some (Nx.Repr.array ~by:"test" (Nx.place here piece))
  in
  Nx.Repr.of_shards p (Iarray.init (Array.length pieces) array)

(* The terms added in their order, from the first. *)
let folded add terms =
  Array.mapi
    (fun i x ->
      let acc = ref x in
      for k = 1 to Array.length terms - 1 do
        acc := add !acc terms.(k).(i)
      done;
      !acc)
    terms.(0)

let equal_terms (type v s) (dt : (v, s) A.Dtype.t) ~msg (want : v array)
    (got : v array) =
  equal ~msg (Nx_support.elements dt) (Array.to_list want) (Array.to_list got)

let law_closes (Summed c) =
  let sums = folded c.add c.terms in
  cover "a NaN sum" (Array.exists c.nan sums);
  cover "a negative zero sum" (Array.exists c.negative_zero sums);
  cover "no element" (Array.mem 0 c.shape);
  cover "a cut beside the sum" (match c.w with Over_a _ -> true | _ -> false);
  let x = partial_value c.w c.dt c.shape c.terms in
  equal_terms c.dt ~msg:"its terms' sums" sums (Nx.to_array x)

let law_scatters (Summed c) =
  let r = Array.length c.shape in
  let free a = match c.w with Over_a c -> a <> c | _ -> true in
  let axes = List.filter free (List.init r Fun.id) in
  assume (axes <> []);
  let a = List.hd (List.rev axes) in
  cover "uneven windows" (c.shape.(a) mod terms c.w <> 0);
  cover "an empty window" (c.shape.(a) < terms c.w);
  let x = partial_value c.w c.dt c.shape c.terms in
  let p = scatter_at c.w a in
  let scattered = Nx.place p x in
  let reduced = Nx.place p (Nx.place (Nx.Placement.closed (sum_at c.w)) x) in
  equal (placement ()) ~msg:"where it lies" p (Nx.placement scattered);
  let shards x = Iarray.to_array (Nx.Repr.shards ~by:"test" x) in
  Array.iteri
    (fun j (a, b) ->
      equal_terms c.dt
        ~msg:(Printf.sprintf "device %d" j)
        (A.to_array a) (A.to_array b))
    (Array.combine (shards reduced) (shards scattered))

let law_spreads (Summed c) =
  let xs = c.terms.(0) in
  let x =
    Nx.Repr.of_array Nx.Host.v (A.of_array c.dt (Iarray.of_array c.shape) xs)
  in
  cover "a negative zero" (Array.exists c.negative_zero xs);
  cover "a NaN" (Array.exists c.nan xs);
  let y = Nx.place (sum_at c.w) x in
  equal (placement ()) ~msg:"where it lies" (sum_at c.w) (Nx.placement y);
  equal_terms c.dt ~msg:"closed" xs (Nx.to_array y)

(* A sum placed at another sum closes, then is placed there: it closes again to
   the first's sums. *)
let law_resummed (Summed c) =
  let other =
    match c.w with Over_b -> Line | Line | Both | Over_a _ -> Over_b
  in
  let x = partial_value c.w c.dt c.shape c.terms in
  let y = Nx.place (sum_at other) x in
  equal (placement ()) ~msg:"where it lies" (sum_at other) (Nx.placement y);
  equal_terms c.dt ~msg:"closed" (folded c.add c.terms) (Nx.to_array y)

(* [Nx.item] of a sum is its element closed: each index's terms added. *)
let law_item_of_a_sum (Summed c) =
  let x = partial_value c.w c.dt c.shape c.terms in
  let sums = folded c.add c.terms in
  let items =
    Array.init (Array.length sums) (fun i ->
        Nx.item (Array.to_list (unravel c.shape i)) x)
  in
  equal_terms c.dt ~msg:"items" sums items

let names = String.concat "; " (List.map Rig.name (Nx.Devices.to_list Mem.v))
let pp_at p = Format.asprintf "%a" Nx.Placement.pp p

let partials =
  group "Placement.partial"
    [
      test "a partial placement numbers its terms in the order its sums list"
        (fun () ->
          equal (placement ()) ~msg:"one sum over a line or the whole mesh"
            (sum_at Line) (sum_at Both);
          not_equal (placement ()) ~msg:"b then a" (sum_at Both)
            (Nx.Placement.partial grid [ "b"; "a" ] []);
          not_equal (placement ()) ~msg:"over one mesh axis or the other"
            (sum_at Over_b)
            (Nx.Placement.partial grid [ "a" ] []);
          not_equal (placement ()) ~msg:"the value whole" Mem.on (sum_at Line);
          equal (placement ()) ~msg:"no sum"
            (Nx.Placement.mesh grid [])
            (Nx.Placement.partial grid [] []));
      test "a partial closes to its cuts, and uncuts to whole terms" (fun () ->
          equal (placement ()) ~msg:"closed" Mem.on
            (Nx.Placement.closed (sum_at Line));
          equal (placement ()) ~msg:"closed keeps the cut"
            (Nx.Placement.mesh grid [ (0, [ "b" ]) ])
            (Nx.Placement.closed (sum_at (Over_a 0)));
          equal (placement ()) ~msg:"uncut keeps the sum" (sum_at Line)
            (Nx.Placement.uncut (sum_at Line));
          equal (placement ()) ~msg:"uncut keeps the sum, the cut made whole"
            (Nx.Placement.partial grid [ "a" ] [])
            (Nx.Placement.uncut (sum_at (Over_a 0)));
          equal (placement ()) ~msg:"closed and uncut" Mem.on
            Nx.Placement.(closed (uncut (sum_at (Over_a 0)))));
      test "a partial prints as partial or as its mesh's sums and cuts"
        (fun () ->
          equal string ~msg:"a line"
            ("partial [" ^ names ^ "]")
            (pp_at (sum_at Line));
          equal string ~msg:"a mesh"
            ("mesh 2x2 [" ^ names ^ "] ~partial:0 ~axis:1/1")
            (pp_at (sum_at (Over_a 1))));
      test "beside a sum is whole on its devices and no sum" (fun () ->
          let x = Nx.place (sum_at Line) (Nx.ones Nx.float32 [| 3 |]) in
          equal (placement ()) Mem.on (Nx.beside x));
      test
        "beside a cut value is whole, and a value at its placement is cut \
         along its own axes" (fun () ->
          let x = Nx.place (Mem.split ~axis:0) (iota [| 4; 3 |]) in
          equal (placement ()) ~msg:"beside" Mem.on (Nx.beside x);
          raises_match
            (Exn.invalid_arg ~sub:"Nx.add: operand 1 lies at split ~axis:0")
            (fun () ->
              Nx.add x (Nx.arange_at (Nx.placement x) Nx.float32 0 3 1));
          equal
            (Nx_support.elements A.Dtype.Float32)
            (Array.to_list
               (Nx.to_array (Nx.add (iota [| 4; 3 |]) (iota [| 3 |]))))
            (Array.to_list
               (Nx.to_array
                  (Nx.add x (Nx.arange_at (Nx.beside x) Nx.float32 0 3 1)))));
    ]

(* What [ds] reach after [f ()]: whether it fits in [over] bytes over what each
   holds at the call. An allocation past a budget first collects what nothing
   reaches, so [f] fits in every budget above the least it fits in. *)
let fits ds f over =
  for _ = 1 to 4 do
    Gc.full_major ();
    List.iter
      (fun d ->
        ignore (Rig.Buffer.create d 0);
        Rig.free_cache d)
      ds
  done;
  let held = List.map Rig.allocated ds in
  List.iter2 (fun d h -> Rig.set_budget d (h + over)) ds held;
  Fun.protect
    ~finally:(fun () -> List.iter (fun d -> Rig.set_budget d max_int) ds)
    (fun () ->
      match ignore (Sys.opaque_identity (f ())) with
      | () -> true
      | exception Rig.Out_of_memory _ -> false)

(* The least budget in [[lo + 1, hi]] that [f] fits in, [f] fitting in [hi] and
   not in [lo]. *)
let rec least ds f lo hi =
  if hi - lo <= 1 then hi
  else
    let mid = (lo + hi) / 2 in
    if fits ds f mid then least ds f lo mid else least ds f mid hi

(* The most each device holds beside a closing of four terms of [shape] over
   Mem, to place [x] whole on each device: a whole window of [w] bytes and,
   where an axis has an element per term, a part of each other term, [3 w / 4],
   else that whole window of each other term, [3 w]. *)
let closing_peak shape =
  let n = Array.fold_left ( * ) 1 shape in
  let terms =
    Array.init 4 (fun k -> Array.init n (fun i -> Float.of_int ((i + k) mod 9)))
  in
  let x = partial_value Line A.Dtype.Float32 shape terms in
  let ds = Nx.Devices.to_list Mem.v in
  let f () = Nx.place Mem.on x in
  ignore (f ());
  let hi = 8 * 4 * n in
  if not (fits ds f hi) then fail "the closing fits in no budget of 8 windows";
  (least ds f 0 hi, 4 * n)

let test_all_reduce_parts () =
  let peak, w = closing_peak [| 8; 1024 |] in
  at_most int ~than:(w + (3 * w / 4)) peak

let test_all_reduce_whole () =
  let peak, w = closing_peak (Array.make 10 3) in
  at_most int ~than:(4 * w) peak;
  greater int ~msg:"more than a part of each other window"
    ~than:(w + (3 * w / 4))
    peak

let test_sum_refusals =
  cases "a boolean, bit, int4 or uint4 value placed at a sum raises" ~id:fst
    [
      ( "bool",
        fun () -> ignore (Nx.place (sum_at Line) (Nx.ones Nx.bool [| 3 |])) );
      ("bit", fun () -> ignore (Nx.place (sum_at Line) (Nx.ones Nx.bit [| 3 |])));
      ( "int4",
        fun () -> ignore (Nx.place (sum_at Line) (Nx.ones Nx.int4 [| 3 |])) );
      ( "uint4",
        fun () -> ignore (Nx.place (sum_at Line) (Nx.ones Nx.uint4 [| 3 |])) );
    ]
    (fun (_, f) -> invalid ~by:"Nx.place" f)

(* S4 holds a device the host does not address, so no kernel library computes on
   it: the additions of a closing have no kernels. *)
let test_bare_closing () =
  let line = Nx.Mesh.v S4.v [ ("x", 4) ] in
  let x =
    Nx.place (Nx.Placement.partial line [ "x" ] []) (Nx.ones Nx.float32 [| 3 |])
  in
  raises_match (Exn.invalid_arg ~sub:"Nx.place: ") (fun () -> Nx.place S4.on x)

let sums =
  group "sums"
    [
      prop "reading a sum adds its terms in their order" summed_case law_closes;
      prop "a reduce-scatter equals the all-reduce then placed, bit for bit"
        summed_case law_scatters;
      prop "a value placed at a sum closes to its bits" summed_case law_spreads;
      prop "a sum placed at another sum closes, then is placed" summed_case
        law_resummed;
      test "an all-reduce adds a part of each window and receives the others'"
        test_all_reduce_parts;
      test "an all-reduce of no axis of an element per term adds whole windows"
        test_all_reduce_whole;
      test "closing a sum on a set without kernels raises" test_bare_closing;
      test_sum_refusals;
    ]

let reads =
  group "item"
    [
      item_law;
      prop "item reads a sum's element, its terms added" summed_case
        law_item_of_a_sum;
    ]

let () =
  exit
    (run "nx place"
       [
         partials;
         leading;
         group "place" (laws @ [ sharing; refusals; held; sums ]);
         reads;
         reshapes;
         units;
         kept_cuts;
       ])
