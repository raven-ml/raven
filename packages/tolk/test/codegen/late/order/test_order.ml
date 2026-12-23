(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Order: a store runs after each load of what it writes that does
   not depend on it. *)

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

(* The kernel that runs [effects], whose order in the sink says nothing of when
   each runs. *)
let kernel effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name:"k" ~opts_to_apply:[] ()) effects

(* Whether the effect [later] of the ordered kernel runs after [first], each by
   its place among the kernel's. *)
let follows sink later first =
  let nth k = List.nth (Ops.src sink) k in
  Ops.reaches ~calls:Skip (nth later) (nth first)

let unchanged k = equal bool true (Order.loads_first k == k)
let i = range 4 0
let j = range 4 1
let unsigned u = Ops.cast u Uint32

(* [x - 1], as an unsigned sum that wraps. *)
let pred x = O.(x + Ops.int ~dtype:Uint32 0xFFFFFFFF)

(* [4 * p + n] as an index of 32 bits, [p] a position read at 64 bits, whose
   sums are unsigned. *)
let row_at n =
  let p = Ops.load (Ops.index (buffer ~dt:Int64 3) [ i ]) [] in
  let wide n = Ops.int ~dtype:Uint64 n in
  let row = Ops.cast O.(Ops.cast p Uint64 * wide 4) Int64 in
  Ops.cast (Ops.cast O.(Ops.cast row Uint64 + wide n) Int64) Int32

(* [3 * p + 5 * i + n] as an index of 32 bits, [p] a position read at 64: summed
   at 64 bits, or at 32. *)
let cell_at ~wide n =
  let p = Ops.load (Ops.index (buffer ~dt:Int64 3) [ i ]) [] in
  let row = O.(i * i32 5) in
  if wide then
    let i64 n = Ops.int ~dtype:Int64 n in
    Ops.cast O.((p * i64 3) + Ops.cast row Int64 + i64 n) Int32
  else O.((Ops.cast p Int32 * i32 3) + row + i32 n)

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
    ( "a lane of a cell, summed at two widths",
      (cell_at ~wide:true 0, 2),
      (cell_at ~wide:false 1, 1) );
  ]

(* Those that start at two constants from one base. *)
let disjoint =
  [
    ("two elements", (i32 3, 1), (i32 4, 1));
    ("runs side by side", (i32 0, 4), (i32 4, 4));
    ("two elements of a trip", (i, 1), (O.(i + i32 1), 1));
    ( "runs side by side in a loop",
      (O.(i * i32 4), 4),
      (O.((i * i32 4) + i32 4), 4) );
    ( "an offset that wraps and the element after",
      (pred (unsigned O.(i + i32 1)), 1),
      (unsigned O.(i + i32 1), 1) );
  ]

let pair (l, n) (s, m) = kernel [ load ~n a l; store ~n:m a s ]

(* The store, the second effect, waits for the load, the first. *)
let waits k =
  let sink = Order.loads_first k in
  equal bool true (follows sink 1 0);
  equal bool false (follows sink 0 1)

let pairs =
  group "a load and a store in no order"
    [
      cases "the store waits where they may reach one element"
        ~id:(fun (n, _, _) -> n)
        overlapping
        (fun (_, l, s) -> waits (pair l s));
      cases "nothing waits where they are shown apart"
        ~id:(fun (n, _, _) -> n)
        disjoint
        (fun (_, l, s) -> unchanged (pair l s));
      test "nothing waits on two buffers" (fun () ->
          unchanged (kernel [ load a i; store (buffer 2) i ]));
      test "the store waits on elements of two sizes" (fun () ->
          let bytes = Ops.bitcast a Uint8 in
          let value = Ops.const ~dtype:Uint8 (`Int Bigint.one) in
          waits (kernel [ load a (i32 0); store ~value bytes (i32 32) ]));
      test "the store waits in registers" (fun () ->
          waits (kernel [ load register i; store register i ]));
    ]

let ordered =
  group "a load and a store of one element, in order, stay as they are"
    [
      test "where the store's value reads the load" (fun () ->
          let l = load a i in
          unchanged (kernel [ l; store ~value:O.(l + one) a i ]));
      test "where the load's storage is after the store" (fun () ->
          let s = store a (i32 3) in
          unchanged (kernel [ load (Ops.after a [ s ]) (i32 3) ]));
      test "where the load's index is after the store" (fun () ->
          let s = store a (i32 3) in
          unchanged (kernel [ load a (Ops.after (i32 3) [ s ]) ]));
      test "where the load is after the loop that stores" (fun () ->
          let filled = Ops.end_ (store a i) [ i ] in
          unchanged (kernel [ load (Ops.after a [ filled ]) (i32 3) ]));
      test "where a store of other storage is between them" (fun () ->
          let first = store a (i32 3) in
          let between = store (Ops.after b [ first ]) (i32 60) in
          unchanged (kernel [ load (Ops.after a [ between ]) (i32 3) ]));
    ]

(* Loops *)

(* [B[i] = A[i]] and [A[j] = 1], a loop each, [A] read after [deps]. *)
let copy ?(deps = []) () =
  Ops.end_ (store ~value:(load (Ops.after a deps) i) b i) [ i ]

let fill ?(into = a) () = Ops.end_ (store into j) [ j ]

(* The loop [k], whose trip copies [from] into [B] in two loops, in no order. *)
let copies_in ?(from = a) k =
  let read range at =
    Ops.end_
      (store ~value:(load from range) b O.((k * i32 4) + range + i32 at))
      [ range ]
  in
  Ops.end_ (Ops.group [ read (range 4 3) 0; read (range 4 4) 32 ]) [ k ]

let loops =
  group "a load and a store of one element in two loops"
    [
      test "the loop that stores waits for the one that loads" (fun () ->
          waits (kernel [ copy (); fill () ]));
      test "the loop that stores waits for the loop around the load's"
        (fun () -> waits (kernel [ copies_in (range 4 2); fill () ]));
      test "a store in a trip waits for the trip's loop that loads" (fun () ->
          let k = range 4 2 in
          let read = Ops.end_ (store ~value:(load a i) b i) [ i ] in
          let write = store a k in
          let sink =
            Order.loads_first
              (kernel [ Ops.end_ (Ops.group [ read; write ]) [ k ] ])
          in
          match Ops.src (Ops.nth (Ops.nth sink 0) 0) with
          | [ _; read; write ] ->
              equal bool true (Ops.reaches ~calls:Skip write read)
          | _ -> failf "a trip holds a loop and a store");
      test "nothing waits where the load is after the other loop" (fun () ->
          unchanged (kernel [ copy ~deps:[ fill () ] () ]));
      test "nothing waits where the loop of the load is after the other"
        (fun () ->
          let after_fill = Ops.after (i32 4) [ fill () ] in
          let k = Ops.range ~dtype:Int32 (Sym after_fill) [ 2 ] in
          unchanged (kernel [ copies_in k ]));
      test "two loops that each load what the other stores are refused"
        (fun () ->
          let swap = Ops.end_ (store ~value:(load b j) a j) [ j ] in
          raises_match (Exn.invalid_arg ~sub:"depends on itself") (fun () ->
              Order.loads_first (kernel [ copy (); swap ])));
    ]

(* Random kernels

   Loads and stores of a few buffers, [slot] the buffer's, each after some of
   those before it: [after] counts back from the access, [1] the one before it.
   An access reaches [length] elements from [at + i * step + j * own], [i] a
   loop both kinds share and [j] a loop of its own. In loops the start is
   computed in [dt] as [(i * step + j * own + up) + (at - up)], whose last
   constant wraps where [dt] is unsigned and [up] is past [at]. *)

type access = {
  stores : bool;
  slot : int;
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
  Format.fprintf ppf "%s %d (i*%d+j*%d+%d)+%d:%d in %a after [%s]"
    (if x.stores then "store" else "load")
    x.slot x.step x.own x.up (x.at - x.up) x.length Dtype.pp x.dt
    (String.concat ";" (List.map string_of_int x.after))

let accesses ~loops ~buffers ~count =
  let open Gen in
  let* buffers in
  let coefficient = if loops then int_range 0 4 else constant 0 in
  let access =
    let+ stores = bool
    and+ slot = int_range 0 (buffers - 1)
    and+ at = int_range 0 11
    and+ length = of_list [ 1; 2; 4 ]
    and+ step = coefficient
    and+ own = coefficient
    and+ dt =
      if loops then of_list Dtype.[ Int32; Uint32; Int64 ]
      else constant Dtype.Int32
    and+ up = if loops then int_range 0 8 else constant 0
    and+ after = list ~size:(int_range 0 3) (int_range 1 6) in
    { stores; slot; at; length; step; own; dt; up; after }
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

(* The nodes of [xs], in their order, those at the places [is_barrier] holds for
   barriers after a store of other storage and what the access is after. Each
   store has a value of its own, and equal loads are one node. *)
let nodes ?(buffer = fun slot -> buffer slot) ?(is_barrier = Fun.const false) xs
    =
  let add nodes x =
    let after = List.map (fun k -> List.nth nodes (k - 1)) x.after in
    let start = start (List.length nodes) x in
    let count = Float.of_int (List.length nodes) in
    let value = Ops.const ~dtype:Float32 (`Float count) in
    let access = if x.stores then store ~value else load in
    let node =
      let n = List.length nodes in
      if is_barrier n then Ops.barrier (store b (i32 n) :: after)
      else access ~n:x.length (Ops.after (buffer x.slot) after) start
    in
    node :: nodes
  in
  List.rev (List.fold_left add [] xs)

(* Whether some trip of the shared loop has the two, of one buffer, reach one
   element. *)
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

(* Whether an order runs each of [n] accesses after those it [waits] for. *)
let has_order n waits =
  let state = Array.make n `New in
  let rec visit k =
    match state.(k) with
    | `Done -> true
    | `Open -> false
    | `New ->
        state.(k) <- `Open;
        let ok = List.for_all visit (waits k) in
        state.(k) <- `Done;
        ok
  in
  List.for_all visit (List.init n Fun.id)

(* The kernel of [xs], with the load and the store of each pair that [free]
   holds for and of which neither depends on the other, and whether an order
   runs those loads first. *)
let drawn free xs =
  let nodes = Array.of_list (nodes xs) and xs = Array.of_list xs in
  let n = Array.length xs and reaches = Ops.reaches ~calls:Skip in
  let all = List.init n Fun.id in
  let is_pair l s =
    (not xs.(l).stores) && xs.(s).stores && xs.(l).slot = xs.(s).slot
    && free xs.(l) xs.(s)
    && not (reaches nodes.(l) nodes.(s) || reaches nodes.(s) nodes.(l))
  in
  let pairs =
    List.concat_map
      (fun s ->
        List.filter_map (fun l -> if is_pair l s then Some (l, s) else None) all)
      all
  in
  let waits k =
    List.map (fun back -> k - back) xs.(k).after
    @ List.filter_map (fun (l, s) -> if s = k then Some l else None) pairs
  in
  (kernel (Array.to_list nodes), pairs, has_order n waits)

(* Accesses at constants are shown apart wherever they are, so that nothing
   waits in a kernel without a pair. *)
let exact count xs =
  let k, pairs, has_order = drawn meet xs in
  cover ~share:0.05 (count ^ ", a pair") (pairs <> [] && has_order);
  cover ~share:0.05 (count ^ ", no pair") (pairs = []);
  if pairs = [] then unchanged k
  else if has_order then
    let sink = Order.loads_first k in
    List.iter (fun (l, s) -> equal bool true (follows sink s l)) pairs
  else
    raises_match (Exn.invalid_arg ~sub:"depends on itself") (fun () ->
        Order.loads_first k)

(* A chain in which each access is after the one before it, but one that may be
   after none. It has more accesses than a word has bits, and so may its first
   few buffers alone. *)
let chained =
  let open Gen in
  let+ xs =
    accesses ~loops:false ~buffers:(int_range 1 6) ~count:(int_range 60 120)
  and+ cut = option (int_range 1 119) in
  List.mapi
    (fun n x ->
      { x with after = (if n = 0 || cut = Some n then [] else [ 1 ]) })
    xs

(* The order asks an int's bits of accesses at once, of those that an access of
   the other kind follows in their buffer. *)
let long_chain xs =
  let is_met later x =
    List.exists (fun y -> y.slot = x.slot && y.stores <> x.stores) later
  in
  let rec met = function
    | [] -> 0
    | x :: later -> Bool.to_int (is_met later x) + met later
  in
  let _, pairs, has_order = drawn meet xs in
  cover ~share:0.05 "chain, a pair, more accesses than are asked at once"
    (pairs <> [] && has_order && met xs > Sys.int_size);
  exact "chain" xs

(* In loops a store may wait for a load that it never meets, and so may two that
   then have no order. *)
let sound xs =
  let k, pairs, _ = drawn meet xs in
  let _, _, has_order = drawn (fun _ _ -> true) xs in
  cover ~share:0.1 "a pair" (pairs <> [] && has_order);
  cover ~share:0.05 "a pair, an offset that wraps"
    (pairs <> [] && has_order && List.exists wraps xs);
  match Order.loads_first k with
  | sink -> List.iter (fun (l, s) -> equal bool true (follows sink s l)) pairs
  | exception Invalid_argument _ -> equal bool false has_order

let random =
  group "of random accesses"
    [
      prop "each store of a few waits for the loads it meets"
        (accesses ~loops:false ~buffers:(Gen.int_range 1 3)
           ~count:(Gen.int_range 2 7))
        (exact "few");
      prop "each store waits for the loads it meets where a long chain is cut"
        chained long_chain;
      prop "each store waits for the loads it meets in loops"
        (accesses ~loops:true ~buffers:(Gen.int_range 1 3)
           ~count:(Gen.int_range 3 7))
        sound;
    ]

(* Barriers *)

let shared slot =
  Shape.placeholder ~slot ~addrspace:Local [ size ] Dtype.Float32

(* A barrier after a store of other storage at [at]. *)
let barrier_at at = Ops.barrier [ store b at ]
let store_after barrier buf at = store (Ops.after buf [ barrier ]) at

(* The barrier of the kernel [first; barrier; last], the second effect, waits
   for the first. *)
let barrier_waits first barrier last =
  equal bool true
    (follows (Order.loads_first (kernel [ first; barrier; last ])) 1 0)

let barriers =
  let phases = shared 3 in
  let barrier = barrier_at (i32 0) in
  group "a load before a barrier and a store after it"
    [
      test "the barrier waits for the load of any element" (fun () ->
          barrier_waits
            (load phases (i32 3))
            barrier
            (store_after barrier phases (i32 9)));
      test "the barrier waits where the store's value reads the load" (fun () ->
          let l = load phases (i32 3) in
          let after = Ops.after phases [ barrier ] in
          barrier_waits l barrier (store ~value:l after (i32 9)));
      test "the barrier waits for the loop of the load" (fun () ->
          let read = Ops.end_ (store ~value:(load phases i) a i) [ i ] in
          barrier_waits read barrier (store_after barrier phases (i32 9)));
      test "the loop of the barrier waits for the load" (fun () ->
          let barrier = barrier_at j in
          let last = Ops.end_ (store_after barrier phases (i32 9)) [ j ] in
          let l = load phases (i32 3) in
          let sink = Order.loads_first (kernel [ l; last ]) in
          let start = Ops.nth (Ops.nth sink 1) 1 in
          equal bool true (Ops.reaches ~calls:Skip start (Ops.nth sink 0)));
      test "one barrier between a load and a store is enough" (fun () ->
          let staged slot = [ store (shared slot) i ] in
          let first = Ops.barrier (staged 3) in
          let second = Ops.barrier (staged 4) in
          let read barrier slot n =
            let l = load (Ops.after (shared slot) [ barrier ]) (i32 3) in
            store ~value:l a (i32 n)
          in
          let reads = [ read first 3 0; read second 4 1 ] in
          let third = Ops.barrier reads in
          let last slot = store_after third (shared slot) (i32 9) in
          unchanged (kernel [ last 3; last 4 ]));
      test "nothing waits where the load is after the barrier" (fun () ->
          let l = load (Ops.after phases [ barrier ]) (i32 3) in
          unchanged (kernel [ l; store_after barrier phases (i32 9) ]));
      test "nothing waits for a load of other storage" (fun () ->
          unchanged
            (kernel [ load a (i32 3); store_after barrier phases (i32 9) ]));
      test "nothing waits for a load of memory that all workgroups reach"
        (fun () ->
          let l = load a (i32 3) in
          unchanged (kernel [ l; store_after barrier a (i32 9) ]));
      test "nothing waits for a load of the thread's own registers" (fun () ->
          let l = load register (i32 3) in
          unchanged (kernel [ l; store_after barrier register (i32 9) ]));
      test "a loop may hold the load, the barrier and the store" (fun () ->
          let l = load phases i in
          let barrier = barrier_at i in
          let last = store_after barrier phases O.(i + i32 9) in
          let effects = Ops.group [ store ~value:l a i; last ] in
          let sink = Order.loads_first (kernel [ Ops.end_ effects [ i ] ]) in
          let nodes = Ops.toposort ~calls:Skip sink in
          let find op = List.filter (Ops.is op) nodes in
          let is_shared u = Ops.addrspace (Ops.nth u 0) = Some Dtype.Local in
          let l = List.find is_shared (find Op.Load) in
          equal bool true
            (Ops.reaches ~calls:Skip (List.hd (find Op.Barrier)) l));
      test "is refused where the last of two barriers in no order can't be it"
        (fun () ->
          (* The first store waits for the load after [last], and the load after
             that store so comes after [last]: only [other] is left to come
             before the second store. *)
          let k ~is_stated =
            let first = store phases (i32 0) in
            let between = load (Ops.after phases [ first ]) (i32 0) in
            let other =
              Ops.barrier
                (store b (i32 0) :: (if is_stated then [ between ] else []))
            in
            let last = barrier_at (i32 1) in
            let read = load (Ops.after phases [ last ]) (i32 0) in
            let second = store (Ops.after phases [ other; read ]) (i32 0) in
            kernel [ first; between; other; last; second ]
          in
          raises_match Exn.invalid_arg (fun () ->
              Order.loads_first (k ~is_stated:false));
          let sink = Order.loads_first (k ~is_stated:true) in
          equal bool true (follows sink 4 1));
      prop "a barrier is between each load and store that can have one"
        Gen.(
          let count = int_range 6 9 in
          pair
            (accesses ~loops:false ~buffers:(int_range 1 2) ~count)
            (list ~size:(constant 9) bool))
        (fun (xs, kinds) ->
          let is_barrier = List.nth kinds in
          (* Barriers and loads after little leave a store several to choose
             from. *)
          let few k x =
            if x.stores && not (is_barrier k) then x
            else { x with after = List.take 1 x.after }
          in
          let xs = List.mapi few xs in
          let nodes = nodes ~buffer:shared ~is_barrier xs
          and xs = Array.of_list xs in
          let node = Array.get (Array.of_list nodes) in
          let follows_first u v = Ops.reaches ~calls:Skip (node u) (node v) in
          let all = List.init (Array.length xs) Fun.id in
          let bars, accesses = List.partition is_barrier all in
          let stores, loads =
            List.partition (fun k -> xs.(k).stores) accesses
          in
          let pairs is_pair =
            List.concat_map
              (fun s ->
                List.filter (fun l -> xs.(l).slot = xs.(s).slot) loads
                |> List.filter_map (is_pair s))
              stores
          in
          (* The loads that one thread's store waits for. *)
          let firsts =
            pairs (fun s l ->
                if
                  meet xs.(l) xs.(s)
                  && not (follows_first l s || follows_first s l)
                then Some (l, s)
                else None)
          in
          (* The barriers of which one is to come after a load. *)
          let choices =
            pairs (fun s l ->
                let is_between b =
                  follows_first s b && not (follows_first l b)
                in
                match List.filter is_between bars with
                | [] -> None
                | between -> Some (l, between))
          in
          let rec can_order edges = function
            | [] ->
                has_order (Array.length xs) (fun k ->
                    List.map (fun back -> k - back) xs.(k).after
                    @ List.filter_map
                        (fun (l, u) -> if u = k then Some l else None)
                        edges)
            | (l, between) :: rest ->
                List.exists (fun b -> can_order ((l, b) :: edges) rest) between
          in
          (* Whether barriers in no order are among those of a choice. *)
          let are_apart b c =
            not (b = c || follows_first b c || follows_first c b)
          in
          let has_choice (_, between) =
            List.exists (fun b -> List.exists (are_apart b) between) between
          in
          match Order.loads_first (kernel nodes) with
          | sink ->
              let is_held (l, between) =
                List.exists (fun b -> follows sink b l) between
              in
              let is_free (l, between) =
                not (List.exists (fun b -> follows_first b l) between)
              in
              cover ~share:0.05 "a barrier that waits"
                (List.exists is_free choices);
              cover ~share:0.01 "a choice of barriers in no order"
                (List.exists (fun c -> is_free c && has_choice c) choices);
              equal bool true (List.for_all is_held choices);
              List.iter
                (fun (l, s) -> equal bool true (follows sink s l))
                firsts
          | exception Invalid_argument _ ->
              cover "no order" true;
              (* A kernel that has an order is refused only where barriers in no
                 order leave a choice: the last may be the wrong one. *)
              equal bool true
                (List.exists has_choice choices
                || not (can_order firsts choices)));
    ]

(* Lost orders *)

let refused sub k =
  raises_match (Exn.invalid_arg ~sub) (fun () -> Order.check (kernel k))

let lost =
  let start = store register (i32 0) in
  let started = Ops.after register [ start ] in
  let total x = store a (i32 0) ~value:x in
  let of_registers =
    "kernel k: a load of its own 64 dtypes.f32 in registers follows no write"
  in
  group "a load of the kernel's own storage"
    [
      test "follows a store of it" (fun () ->
          Order.check (kernel [ total (load started (i32 0)) ]));
      test "is refused where it lost that store" (fun () ->
          refused of_registers [ start; total (load register (i32 0)) ]);
      test "names memory that a workgroup shares" (fun () ->
          let shared =
            Shape.placeholder ~slot:2 ~addrspace:Local [ 8 ] Dtype.Int32
          in
          let set = Ops.store (Ops.index shared [ i32 0 ]) (i32 1) in
          refused "its own 8 dtypes.i32 in shared memory"
            [ set; total (Ops.cast (load shared (i32 0)) Float32) ]);
      test "follows a store that its place is after" (fun () ->
          let place = Ops.after (i32 0) [ start ] in
          Order.check (kernel [ total (load register place) ]));
      test "follows a store that a loop around it starts after" (fun () ->
          let bound = Ops.after (i32 4) [ fill ~into:register () ] in
          let k = Ops.range ~dtype:Int32 (Sym bound) [ 2 ] in
          Order.check (kernel [ copies_in ~from:register k ]));
      test "is refused in a loop that starts after no store" (fun () ->
          refused of_registers
            [ fill ~into:register (); copies_in ~from:register (range 4 2) ]);
      test "is not served by a store of other storage" (fun () ->
          let other = Ops.after register [ store b (i32 0) ] in
          refused of_registers [ start; total (load other (i32 0)) ]);
      test "is refused where the kernel holds no store" (fun () ->
          refused of_registers [ total (load register (i32 0)) ]);
      test "may be of a parameter that nothing writes" (fun () ->
          Order.check (kernel [ start; total (load b (i32 0)) ]));
    ]

let () =
  exit (run "Tolk.Order" [ pairs; ordered; loops; random; barriers; lost ])
