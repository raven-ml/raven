(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Order: a kernel with a load and a store that may reach one
   element, neither depending on the other, refused. *)

open Windtrap
open Tolk
module O = Ops.O

let size = 64
let i32 n = Ops.int ~dtype:Int32 n
let buffer ?(dt = Dtype.Float32) slot = Shape.param ~shape:[ Int size ] slot dt
let a = buffer 0
let b = buffer 1
let register = Shape.placeholder ~slot:2 ~addrspace:Reg [ size ] Dtype.Float32
let one = Ops.const ~dtype:Float32 (`Float 1.)
let range bound id = Ops.range ~dtype:Int32 (Sym (i32 bound)) [ id ]

(* The [n] elements of [buf] from [start]. *)
let elements buf start n =
  if n = 1 then Ops.index buf [ start ]
  else Ops.v Op.Shrink ~src:[ buf; start; i32 n ]

let load ?(n = 1) buf start = Ops.load (elements buf start n) []

let store ?(n = 1) ?(value = one) buf start =
  let lanes =
    if n = 1 then value else Shape.stack (List.init n (fun _ -> value))
  in
  Ops.store (elements buf start n) lanes

let lane x = if Shape.shape x = [] then x else Ops.index x [ Ops.int 0 ]

(* A kernel that stores each of [loads] into [b], and runs [stores]. *)
let kernel ?(name = "k") loads stores =
  let keep i l = store ~value:(lane l) b (i32 i) in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name ~opts_to_apply:[] ())
    (List.mapi keep loads @ stores)

(* A lowered kernel's loops are chained. *)
let check k = Order.check (Linearizer.add_control_flow k)

let refuses ?(sub = "") k =
  raises_match (Exn.invalid_arg ~sub) (fun () -> check k)

let i = range 4 0
let j = range 4 1
let l = range 4 2
let unsigned u = Ops.cast u Uint32

(* [x - 1], as an unsigned sum that wraps. *)
let pred x = O.(x + Ops.int ~dtype:Uint32 0xFFFFFFFF)

(* [x + n], [n] a constant under a cast. *)
let plus_cast x n = O.(x + Ops.v Cast ~src:[ Ops.int n ] ~arg:(Dtype Int32))

(* [4 * p + n] as an index of 32 bits, [p] a position read at 64 bits, whose
   sums are unsigned. *)
let row_at n =
  let p = Ops.load (Ops.index (buffer ~dt:Int64 3) [ i ]) [] in
  let wide n = Ops.int ~dtype:Uint64 n in
  let row = Ops.cast O.(Ops.cast p Uint64 * wide 4) Int64 in
  Ops.cast (Ops.cast O.(Ops.cast row Uint64 + wide n) Int64) Int32

(* [(start, length)] of a load and of a store of [a], in no order. *)
let overlapping =
  [
    ("one element", (i32 3, 1), (i32 3, 1));
    ("an element of a run", (i32 3, 1), (i32 0, 4));
    ("the last element of a run", (i32 3, 4), (i32 6, 4));
    ("one element of a loop", (i, 1), (i, 1));
    ( "runs a lane apart in a loop",
      (O.(i * i32 4), 4),
      (O.((i * i32 4) + i32 3), 4) );
    ("an element a loop reaches", (i32 3, 1), (i, 1));
    ("elements of two loops", (i, 1), (j, 1));
    ("elements of two loops that meet once", (i, 1), (O.(j + i32 3), 1));
    ( "a run that a loop's steps reach by an element",
      (i32 6, 2),
      (O.((j * i32 8) + i32 3), 4) );
    ( "a run that a loop's steps reach by an element, by a shift",
      (i32 6, 2),
      (O.((j lsl i32 3) + i32 3), 4) );
    ("a row and an element of any", (O.(i * i32 4), 4), (O.((i * i32 4) + j), 1));
    ( "a run from an offset that wraps",
      (pred (unsigned O.(i + i32 1)), 2),
      (unsigned O.(i + i32 1), 1) );
    ("one element, its starts of two types", (i, 1), (Ops.cast i Int64, 1));
    ("one element, one start unsigned", (unsigned i, 1), (i, 1));
    ("a lane of a row at a position and the row", (row_at 3, 1), (row_at 0, 4));
  ]

let disjoint =
  [
    ("two elements", (i32 3, 1), (i32 4, 1));
    ("runs side by side", (i32 0, 4), (i32 4, 4));
    ("two elements of a trip", (i, 1), (O.(i + i32 1), 1));
    ( "runs side by side in a loop",
      (O.(i * i32 4), 4),
      (O.((i * i32 4) + i32 4), 4) );
    ("the halves two loops reach", (i, 1), (O.(j + i32 4), 1));
    ( "a row and an element of the next",
      (O.(i * i32 8), 4),
      (O.((i * i32 8) + (j + i32 4)), 1) );
    ( "a run between those a loop steps over",
      (i32 6, 2),
      (O.((j * i32 8) + i32 2), 4) );
    ( "runs between those a loop steps over, in a loop",
      (O.((i * i32 32) + i32 7), 1),
      (O.((i * i32 32) + (j * i32 8) + i32 3), 4) );
    ( "a run between those a loop steps over, by a shift",
      (i32 6, 2),
      (O.((j lsl i32 3) + i32 2), 4) );
    ( "a run between those a loop steps over, in loops of other steps",
      (O.((i * i32 18) + (l * i32 6) + (j * i32 4)), 2),
      (O.((i * i32 18) + (l * i32 6) + i32 2), 2) );
    ( "an offset that wraps and the element after",
      (pred (unsigned O.(i + i32 1)), 1),
      (unsigned O.(i + i32 1), 1) );
    ( "two elements, their offsets under casts",
      (plus_cast i 1, 1),
      (plus_cast i 2, 1) );
    ("lanes of a row at a position", (row_at 1, 1), (row_at 2, 2));
  ]

let pair (l, n) (s, m) = kernel [ load ~n a l ] [ store ~n:m a s ]

let pairs =
  group "a load and a store in no order"
    [
      cases "are refused where they may reach"
        ~id:(fun (n, _, _) -> n)
        overlapping
        (fun (_, l, s) -> refuses (pair l s));
      cases "are accepted where they reach"
        ~id:(fun (n, _, _) -> n)
        disjoint
        (fun (_, l, s) -> check (pair l s));
      test "are accepted on two buffers" (fun () ->
          check (kernel [ load a i ] [ store (buffer 2) i ]));
      test "are refused on elements of two sizes" (fun () ->
          let bytes = Ops.bitcast a Uint8 in
          refuses
            (kernel
               [ load a (i32 0) ]
               [
                 store
                   ~value:(Ops.const ~dtype:Uint8 (`Int Bigint.one))
                   bytes (i32 32);
               ]));
      test "are refused in registers" (fun () ->
          refuses (kernel [ load register i ] [ store register i ]));
      test "are named, with their kernel" (fun () ->
          refuses
            ~sub:
              "kernel shifted: the load of p0 at 2, of length 4, and the store \
               at 3, of length 1, may reach one element"
            (kernel ~name:"shifted" [ load ~n:4 a (i32 2) ] [ store a (i32 3) ]));
    ]

let ordered =
  group "a load and a store of one element, in order, are accepted"
    [
      test "where the store's value reads the load" (fun () ->
          let l = load a i in
          check (kernel [ l ] [ store ~value:O.(l + one) a i ]));
      test "where the load's storage is after the store" (fun () ->
          let s = store a (i32 3) in
          check (kernel [ load (Ops.after a [ s ]) (i32 3) ] []));
      test "where the load's index is after the store" (fun () ->
          let s = store a (i32 3) in
          check (kernel [ load a (Ops.after (i32 3) [ s ]) ] []));
      test "where the load is after the loop that stores" (fun () ->
          let filled = Ops.end_ (store a i) [ i ] in
          check (kernel [ load (Ops.after a [ filled ]) (i32 3) ] []));
      test "where a store of other storage is between them" (fun () ->
          let first = store a (i32 3) in
          let between = store (Ops.after b [ first ]) (i32 60) in
          check (kernel [ load (Ops.after a [ between ]) (i32 3) ] []));
    ]

(* Loops

   [add_control_flow] runs one of two loops in no order first. That orders none
   of what they access. *)

(* [B[i] = A[i]] and [A[j] = 1], a loop each, [A] read after [deps]. *)
let copy ?(deps = []) () =
  Ops.end_ (store ~value:(load (Ops.after a deps) i) b i) [ i ]

let fill () = Ops.end_ (store a j) [ j ]
let sink = kernel []

(* The loop [k], whose trip copies from [A] into [B] in two loops, in no
   order. *)
let copies_in k =
  let read range at =
    Ops.end_
      (store ~value:(load a range) b O.((k * i32 4) + range + i32 at))
      [ range ]
  in
  Ops.end_ (Ops.group [ read (range 4 3) 0; read (range 4 4) 32 ]) [ k ]

let loops =
  group "a load and a store of one element in two loops"
    [
      test "are refused where nothing orders the loops" (fun () ->
          refuses (sink [ copy (); fill () ]);
          refuses (sink [ fill (); copy () ]));
      test "are accepted where the load is after the other loop" (fun () ->
          check (sink [ copy ~deps:[ fill () ] () ]));
      test "are accepted where the loop of the load is after the other"
        (fun () ->
          let after_fill = Ops.after (i32 4) [ fill () ] in
          let k = Ops.range ~dtype:Int32 (Sym after_fill) [ 2 ] in
          check (sink [ copies_in k ]));
      test "are refused where nothing orders the loop around the load's"
        (fun () ->
          let copies = copies_in (range 4 2) in
          refuses (sink [ copies; fill () ]);
          refuses (sink [ fill (); copies ]));
    ]

(* Random kernels

   Loads and stores of [a], each after some of those before it: [after] counts
   back from the access, [1] the one before it. An access reaches [length]
   elements from [at + i * step + j * own], [i] a loop both kinds share and [j]
   a loop of its own. In loops the start is computed in [dt] as [(i * step + j *
   own + up) + (at - up)], whose last constant wraps where [dt] is unsigned and
   [up] is past [at]. *)

type access = {
  stores : bool;
  at : int;
  length : int;
  step : int;
  own : int;
  dt : Dtype.t;
  up : int;
  after : int list;
}

let wraps x = Dtype.is_unsigned x.dt && x.up > x.at && (x.step > 0 || x.own > 0)

let pp_access ppf x =
  Format.fprintf ppf "%s (i*%d+j*%d+%d)+%d:%d in %a after [%s]"
    (if x.stores then "store" else "load")
    x.step x.own x.up (x.at - x.up) x.length Dtype.pp x.dt
    (String.concat ";" (List.map string_of_int x.after))

let accesses ~loops ~count =
  let open Gen in
  let coefficient = if loops then int_range 0 4 else constant 0 in
  let access =
    let+ stores = bool
    and+ at = int_range 0 11
    and+ length = of_list [ 1; 2; 4 ]
    and+ step = coefficient
    and+ own = coefficient
    and+ dt =
      if loops then of_list Dtype.[ Int32; Uint32; Int64 ]
      else constant Dtype.Int32
    and+ up = if loops then int_range 0 8 else constant 0
    and+ after = list ~size:(int_range 0 3) (int_range 1 6) in
    { stores; at; length; step; own; dt; up; after }
  in
  with_pp
    (Format.pp_print_list pp_access)
    (map
       (List.mapi (fun n x ->
            { x with after = List.filter (fun k -> k <= n) x.after }))
       (list ~size:count access))

let trips = 3

let start n x =
  let constant k =
    let k = if Dtype.is_unsigned x.dt then k land 0xFFFFFFFF else k in
    Ops.int ~dtype:x.dt k
  in
  let term r k = if k = 0 then [] else [ O.(Ops.cast r x.dt * constant k) ] in
  match term (range trips 0) x.step @ term (range trips (n + 1)) x.own with
  | [] -> constant x.at
  | terms ->
      let base = List.fold_left O.( + ) (constant x.up) terms in
      O.( + ) base (constant (x.at - x.up))

(* The nodes of [xs], in their order. Equal accesses are one node. *)
let nodes xs =
  let add nodes x =
    let after = List.map (fun k -> List.nth nodes (k - 1)) x.after in
    let start = start (List.length nodes) x in
    let access = if x.stores then store ~value:one else load in
    access ~n:x.length (Ops.after a after) start :: nodes
  in
  List.rev (List.fold_left add [] xs)

(* Whether some trip of the shared loop has the two reach one element. *)
let meet x y =
  let trips_of k = if k = 0 then [ 0 ] else List.init trips Fun.id in
  let starts x i =
    List.map (fun j -> x.at + (i * x.step) + (j * x.own)) (trips_of x.own)
  in
  let met i =
    List.exists
      (fun p ->
        List.exists (fun q -> p < q + y.length && q < p + x.length) (starts y i))
      (starts x i)
  in
  (* An access that does not run in the shared loop runs beside each trip. *)
  List.exists met (List.init trips Fun.id)

(* The kernel of [xs], whether it has a load and a store that meet, neither
   depending on the other, and whether the check refuses it. *)
let checked xs =
  let nodes = nodes xs in
  let reaches = Ops.reaches ~calls:Skip in
  let clash (x, u) (y, v) =
    x.stores <> y.stores && meet x y && not (reaches u v || reaches v u)
  in
  let rec any = function
    | [] -> false
    | x :: rest -> List.exists (clash x) rest || any rest
  in
  let refused =
    match check (kernel [] nodes) with
    | () -> false
    | exception Invalid_argument _ -> true
  in
  (any (List.combine xs nodes), refused)

(* Accesses at constants, up to more than the bits of an int: their bounds are
   their elements, so the check refuses exactly the kernels with a pair. *)
let exact count xs =
  let expected, refused = checked xs in
  cover ~share:0.05 (count ^ ", refused") expected;
  cover ~share:0.05 (count ^ ", accepted") (not expected);
  equal bool expected refused

(* A chain in which each access is after the one before it, but one that may be
   after none. *)
let chained =
  let open Gen in
  let+ xs = accesses ~loops:false ~count:(int_range 60 140)
  and+ cut = option (int_range 1 139) in
  List.mapi
    (fun n x ->
      { x with after = (if n = 0 || cut = Some n then [] else [ 1 ]) })
    xs

let sound xs =
  let pair, refused = checked xs in
  cover ~share:0.1 "a pair" pair;
  cover ~share:0.05 "a pair, an offset that wraps" (pair && List.exists wraps xs);
  if pair then equal bool true refused

let random =
  group "of random accesses"
    [
      prop "refuses the kernels of a few with a pair, and no other"
        (accesses ~loops:false ~count:(Gen.int_range 2 5))
        (exact "few");
      prop "refuses a long chain where it is cut across a pair, and no other"
        chained (exact "chain");
      prop "refuses every kernel with a pair in loops"
        (accesses ~loops:true ~count:(Gen.int_range 2 5))
        sound;
    ]

let () = exit (run "Tolk.Order" [ pairs; ordered; loops; random ])
