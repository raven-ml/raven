(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Trips: how many trips of a loop run as one, and that a kernel
   then computes what it does with each trip on its own, run in a toy
   instruction set. *)

open Windtrap
open Tolk
module O = Ops.O

let uop = Testable.make ~pp:Ops.pp ~equal:Ops.equal
let f32 = Dtype.Float32
let loop n axis = Ops.range ~axis_type:Weak (Int n) [ axis ]
let buffer ?(dtype = f32) slot n = Shape.param ~shape:[ Int n ] slot dtype
let read slot n i = Ops.index (buffer slot n) [ i ]

let of_effects effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name:"test" ~opts_to_apply:[] ()) effects

(* The kernel that stores [values], each at its place in argument 0. *)
let kernel values =
  let out = buffer 0 (List.length values) in
  let store k v = Ops.store (Ops.index out [ Ops.int k ]) v in
  of_effects (List.mapi store values)

let machine = { Toy.general = 24; vector = 32 }

(* An NVIDIA GPU whose code is C, and one whose code tolk writes, here in the
   toy instructions, whose threads wait for each load. A thread of either has
   255 registers. *)
let in_c =
  Cstyle.without_compiler (Kernel_calls.target_of_string "CUDA:CUDA:sm_89")

let one_by_one = Renderer.variant ~name:"toy" ~isa:(Toy.isa machine) in_c

let waits =
  let kept = Fun.const [] in
  let room _ ~workgroups:_ ~threads:_ = List.map (Fun.const max_int) in
  Some (Isa.Waits { latency = Fun.const 1; busy = Fun.const 0; kept; room })

let gpu =
  Renderer.variant ~name:"waiting toy"
    ~isa:{ (Toy.isa machine) with pace = waits }
    in_c

(* How many trips run as one *)

let i = loop 100 0
let sum x r = Ops.reduce x Op.Add [ r ]

let add_all = function
  | x :: xs -> List.fold_left Ops.add x xs
  | [] -> assert false

(* A sum of [n] trips of one load. *)
let trips_of n =
  let r = loop n 0 in
  (kernel [ sum (read 1 n r) r ], r)

(* A sum of [n] loads a trip. *)
let loads n =
  (kernel [ sum (add_all (List.init n (fun k -> read (k + 1) 100 i))) i ], i)

(* A sum around one of [n] terms: the kernel, and the loops of the two. *)
let nested n =
  let j = loop n 1 in
  let x = read 1 (100 * n) O.((i * Ops.int n) + j) in
  (kernel [ sum (sum x j) i ], i, j)

(* The four products of the lanes of [x] and of [y], added one lane after the
   other in a loop. *)
let lanes_of_products x y =
  let four f = Shape.stack (List.init 4 f) in
  let products = Ops.mul (four x) (four y) in
  let lane k = Ops.index products [ Ops.int k ] in
  kernel [ sum (add_all (List.init 4 lane)) i ]

let of_loads =
  let at slot k = read slot 400 O.((i * Ops.int 4) + Ops.int k) in
  (lanes_of_products (at 1) (at 2), i)

let of_trips =
  let trip k = Ops.cast O.(i + Ops.int k) f32 in
  (lanes_of_products trip trip, i)

(* A sum of trips that a loop repeats until its condition holds, which alone
   reads the trip. *)
let repeating =
  let again = Ops.loop 1 in
  let cell effects = Ops.index (Ops.after (buffer 2 1) effects) [ Ops.int 0 ] in
  let step = Ops.store (cell [ again ]) (Ops.float ~dtype:f32 1.) in
  let cond = Ops.lt (cell [ step ]) (Ops.cast i f32) in
  let repeated = Ops.backedge step ~loop:again ~cond in
  let x = Ops.index (Ops.after (buffer 1 100) [ repeated ]) [ i ] in
  kernel [ sum x i ]

(* [n] sums over one loop of the value it loads, each times its own factor. *)
let sums n =
  let x = read 1 100 i in
  let scaled k = Ops.mul x (Ops.float ~dtype:f32 (Float.of_int (k + 2))) in
  (kernel (List.init n (fun k -> sum (scaled k) i)), i)

(* A loop whose size the launch gives. *)
let launched axis =
  let most = `Int (Bigint.of_int max_int) in
  let n = Ops.variable ~dtype:Int64 "n" (`Int Bigint.one) most in
  Ops.range ~axis_type:Weak (Sym n) [ axis ]

let unknown =
  let r = launched 0 in
  (kernel [ sum (read 1 100 r) r ], r)

let around_unknown =
  let x = read 1 100 O.(i + launched 1) in
  (kernel [ sum (sum x (launched 1)) i ], i)

(* A loop that adds what each trip loads to one element of memory, and one that
   loads nothing else. *)
let in_order = Ops.range ~axis_type:Loop (Int 100) [ 0 ]
let total = Ops.index (Ops.after (buffer 0 1) [ in_order ]) [ Ops.int 0 ]

let adding x =
  (of_effects [ Ops.end_ (Ops.store total x) [ in_order ] ], in_order)

let in_place = adding (Ops.add total (read 1 100 in_order))
let in_place_alone = adding (Ops.mul total total)

(* A loop that stores one of two values it computes from each trip's load, by a
   flag, and one that loads the value where the flag says so. *)
let choosing flag =
  let x = read 1 100 in_order in
  adding (Ops.where flag (Ops.mul x x) (Ops.add x x))

let flag_at k = Ops.lt (read 2 100 k) (Ops.float ~dtype:f32 0.)

let guarded =
  let place = Shape.valid in_order (flag_at (Ops.int 0)) in
  adding (Ops.add total (Ops.index (buffer 1 100) [ place ]))

(* A loop that stores a sum of 4 values, each one of two by [flag], in lanes. *)
let in_lanes flag =
  let j = Ops.range ~axis_type:Upcast (Int 4) [ 1 ] in
  let at slot = read slot 400 O.((in_order * Ops.int 4) + j) in
  let x = at 1 and y = at 3 in
  adding (sum (Ops.where (flag j) (Ops.mul x y) (Ops.add x y)) j)

(* A loop that stores 8 values added up, each one of two by one flag. *)
let by_one_flag =
  let flag = flag_at (Ops.int 0) and x = read 1 100 in_order in
  let either k =
    let c = Ops.float ~dtype:f32 (Float.of_int k) in
    Ops.where flag (Ops.mul x c) (Ops.add x c)
  in
  fst (adding (add_all (List.init 8 (fun k -> either (k + 2)))))

let of_counts = (kernel [ sum (Ops.cast i Float32) i ], i)

(* 32 trips around 32 that each load by their own trip alone, so that the inner
   loop's loads are none of the outer one's. *)
let square =
  let i = loop 32 0 and j = loop 32 1 in
  let x = Ops.maximum (read 1 32 i) (read 2 32 j) in
  (kernel [ sum (sum x j) i ], i)

(* 100 trips that each add, to a load, [n] sums of a loop before them. *)
let after_sums n =
  let j = loop 200 1 in
  let before k = sum (read 1 400 O.(j + Ops.int k)) j in
  (kernel [ sum (add_all (read 2 100 i :: List.init n before)) i ], i)

(* A sum of loads in one loop with a store of each load. *)
let beside_a_store =
  let x = read 1 100 i in
  let copy = Ops.store (Ops.index (buffer 2 100) [ i ]) x in
  let sink = kernel [ sum x i ] in
  (Ops.replace sink ~src:(Ops.end_ copy [ i ] :: Ops.src sink), i)

(* A loop whose trips store to memory that a workgroup's threads share. *)
let to_shared =
  let shared = Shape.placeholder ~slot:7 ~addrspace:Local [ 100 ] f32 in
  let store = Ops.store (Ops.index shared [ i ]) (read 1 100 i) in
  let read = Ops.index (Ops.after shared [ Ops.end_ store [ i ] ]) [ i ] in
  let stored = Ops.store (Ops.index (buffer 0 100) [ i ]) read in
  (of_effects [ Ops.end_ stored [ i ] ], i)

let of_volatile =
  let x = Shape.param ~shape:[ Int 100 ] ~volatile:true 1 f32 in
  (kernel [ sum (Ops.index x [ i ]) i ], i)

(* Two sums of one loop, of a load and, listed after, of a sum of [n] loads. *)
let beside n =
  let sink, i, _ = nested n in
  let stored = Ops.src (Ops.nth sink 0) in
  (kernel [ sum (read 2 100 i) i; List.nth stored 1 ], i)

let around n =
  let sink, i, _ = nested n in
  (sink, i)

let inside n =
  let sink, _, j = nested n in
  (sink, j)

let lowered ren sink = Codegen.full_rewrite_to_sink sink ren

(* The trips left of the loop [r] of [sink], if it is left. *)
let trips_left sink r =
  let same u = Ops.is Op.Range u && Ops.axis_id u = Ops.axis_id r in
  lowered gpu sink |> Ops.toposort ~calls:Skip |> List.find_opt same
  |> Option.map (fun u -> Shape.to_z (Ops.nth u 0) |> Bigint.to_int)

let counts =
  cases "leaves a loop"
    ~id:(fun (id, _, _) -> id)
    [
      ("4 trips of 128 with a load each", trips_of 128, Some 4);
      ("2 of 70, 6 being written out", trips_of 70, Some 2);
      ("none of 37, where one trip would be left", trips_of 37, None);
      ("none of 32", trips_of 32, None);
      ("none of 3", trips_of 3, None);
      ("10 of 100 with 3 loads each", loads 3, Some 10);
      ("25 of 100 with 8, read by lanes of their products", of_loads, Some 25);
      ("none of 4 inside another", inside 4, None);
      ("12 of 100 around those 4", around 4, Some 12);
      ("16 of 100 around those 4, beside a load", beside 4, Some 16);
      ("100 around a loop that is left", around 64, Some 100);
      ("3 of 100 that add to one element of memory", in_place, Some 3);
      ("3 of 100 that also store what they add", beside_a_store, Some 3);
      ("100 that load only what they store", in_place_alone, Some 100);
      ( "100 that store one of two values by a flag for all",
        choosing (flag_at (Ops.int 0)),
        Some 100 );
      ( "100 that store lanes of one of two values by a flag for all",
        in_lanes (fun _ -> flag_at (Ops.int 0)),
        Some 100 );
      ( "100 that store lanes by a flag each, the same for all",
        in_lanes flag_at,
        Some 100 );
      ( "25 of 100 that store lanes by a mask of constants",
        in_lanes (fun j -> Ops.lt j (Ops.int 3)),
        Some 25 );
      ( "6 of 100 that do by a flag of their own",
        choosing (flag_at in_order),
        Some 6 );
      ("3 of 100 that load under a flag for all", guarded, Some 3);
      ("100 that load nothing", of_counts, Some 100);
      ("3 of 100 that read 120 sums of a loop before", after_sums 120, Some 3);
      ("32 around 32, whose copies are bounded together", square, Some 32);
      ("100 that take lanes of what they compute", of_trips, Some 100);
    ]
    (fun (_, (sink, r), expected) ->
      equal (option int) expected (trips_left sink r))

let left_alone =
  cases "leaves a kernel as it is"
    ~id:(fun (id, _) -> id)
    [
      ("whose loop has 17 loads a trip", fst (loads 17));
      ("whose loop repeats another", repeating);
      ("whose loop stores to shared memory", fst to_shared);
      ("whose loop reads volatile memory", fst of_volatile);
      ("whose loop's size the launch gives", fst unknown);
      ("whose loop is around such a loop", fst around_unknown);
      ("whose 253 sums leave 2 registers", fst (sums 253));
    ]
    (fun (_, sink) -> equal uop (lowered one_by_one sink) (lowered gpu sink))

let branches =
  test "branches at most once for each side of a flag" (fun () ->
      let is_branch u = Option.is_some (Isa.branch_condition u) in
      let nodes = Ops.toposort ~calls:Skip (lowered gpu by_one_flag) in
      let branches = List.length (List.filter is_branch nodes) in
      at_most int ~than:2 branches;
      at_least int ~than:1 branches)

let as_given =
  cases "is the kernel where threads are not known to wait" ~id:fst
    [ ("in C", in_c); ("in the instructions", one_by_one) ]
    (fun (_, ren) ->
      let sink = fst in_place in
      equal uop sink (Trips.run_together ren sink))

(* A loop holds the loads of the trips it runs as one, and those left follow
   it. *)
let written_out =
  cases "a loop lists the values of the trips it runs as one, and of those left"
    ~id:(Printf.sprintf "of %d") [ 3; 32; 37; 64; 4096 ] (fun n ->
      let sink = fst (trips_of n) in
      let lines = Ops.src (Ops.nth (Codegen.linearize sink gpu) 1) in
      let loaded u =
        match Option.map (String.split_on_char '.') (Isa.code u) with
        | Some [ "ld"; lanes ] -> int_of_string lanes
        | Some [ "ld" ] -> 1
        | _ -> 0
      in
      let as_one = min n 32 in
      let left = if n > as_one then n mod as_one else 0 in
      equal int (as_one + left)
        (List.fold_left (fun values u -> values + loaded u) 0 lines))

(* What a kernel computes *)

let same_bits =
  prop "stores the bits that it does with each trip on its own" ~count:100
    Reductions.drawn (fun d ->
      let one = Reductions.stored one_by_one d in
      let nan (_, (v : Dtype.const)) =
        match v with `Float x -> Float.is_nan x | _ -> false
      in
      let loops ren =
        lowered ren (Reductions.kernel d)
        |> Ops.toposort ~calls:Skip
        |> List.filter (Ops.is Op.Range)
        |> List.map (fun r -> Ops.nth r 0)
      in
      Reductions.cover_shapes d;
      cover "trips run as one"
        (not (List.equal ( == ) (loops gpu) (loops one_by_one)));
      cover "a sum of products" (Reductions.adds_a_product d);
      cover "a sum in blocks" (Reductions.in_blocks d);
      cover "a NaN" (List.exists nan one);
      equal (list (pair int Dtypes.const)) one (Reductions.stored gpu d))

let negative_zeros =
  test "adds negative zeros to zero, as its loop does" (fun () ->
      let sink = fst (trips_of 3) in
      let stored ren =
        let lines = Ops.src (Ops.nth (Codegen.linearize sink ren) 1) in
        let inputs = [ (1, Array.make 3 (`Float (-0.))) ] in
        List.map (fun (s : Toy.store) -> s.value) (Toy.run ~inputs lines)
      in
      equal (list Dtypes.value) [ `Float 0. ] (stored one_by_one);
      equal (list Dtypes.value) [ `Float 0. ] (stored gpu))

(* A loop that stores. Each trip stores the sum of its loads at a place that
   memory gives, less what was there if it [reads_before], and plus what the
   first cell held before the loop if it [reads_first]. If it [reads_after], it
   stores twice what it finds there to an element of its own, and if it
   [stores_twice], it then stores one more than the sum at another place. *)
type storing = {
  trips : int;
  inner : int; (* the trips of a loop inside, whose points are trips *)
  cells : int;
  loads : int;
  apart : bool; (* each trip stores to a cell of its own *)
  reads_before : bool;
  reads_first : bool;
  reads_after : bool;
  stores_twice : bool;
  seed : int;
}

let storing =
  let open Gen in
  let pp ppf w =
    Format.fprintf ppf "%d by %d trips, %d cells, %d loads%s%s%s%s%s, seed %d"
      w.trips w.inner w.cells w.loads
      (if w.apart then ", apart" else "")
      (if w.reads_before then ", read before" else "")
      (if w.reads_first then ", the first read" else "")
      (if w.reads_after then ", read after" else "")
      (if w.stores_twice then ", stored twice" else "")
      w.seed
  in
  with_pp pp
    (let+ trips = int_range 1 70
     and+ inner = frequency [ (2, constant 1); (1, int_range 2 5) ]
     and+ cells = int_range 1 5
     and+ loads = int_range 1 6
     and+ apart = bool
     and+ reads_before = bool
     and+ reads_first = bool
     and+ reads_after = bool
     and+ stores_twice = bool
     and+ seed = int_range 0 1_000_000 in
     let cells = if apart then trips * inner else cells in
     {
       trips;
       inner;
       cells;
       loads;
       apart;
       reads_before;
       reads_first;
       reads_after;
       stores_twice;
       seed;
     })

(* The arguments: the cells, what trips find there, the places of their two
   stores, and from [first_load] on what they load. *)
let found_slot = 1
let place_slot = 2
let again_slot = 3
let first_load = 4
let points w = w.trips * w.inner

let arguments w =
  let state = Random.State.make [| w.seed |] in
  let n = points w in
  let places () = Array.init n (fun _ -> Random.State.int state w.cells) in
  let own = Array.init n Fun.id in
  Array.sort (fun _ _ -> Random.State.int state 3 - 1) own;
  let place = if w.apart then own else places () in
  let again = if w.apart then own else places () in
  let drawn n =
    Array.init n (fun _ -> Float.of_int (Random.State.int state 19 - 9))
  in
  (place, again, drawn w.cells, List.init w.loads (fun _ -> drawn n))

(* What the loop leaves in the cells and what its trips find. *)
let in_turn w =
  let place, again, cells, loads = arguments w in
  let held = Array.copy cells and found = Array.make (points w) 0. in
  for t = 0 to points w - 1 do
    let sum = List.fold_left (fun sum x -> sum +. x.(t)) 0. loads in
    let sum = if w.reads_first then sum +. cells.(0) else sum in
    let p = place.(t) in
    held.(p) <- (if w.reads_before then sum -. held.(p) else sum);
    if w.reads_after then found.(t) <- 2. *. held.(p);
    if w.stores_twice then held.(again.(t)) <- sum +. 1.
  done;
  (held, found)

let storing_kernel w =
  let n = points w in
  let range n axis = Ops.range ~axis_type:Loop (Int n) [ axis ] in
  let outer = range w.trips 0 and inside = range w.inner 1 in
  let loops = if w.inner = 1 then [ outer ] else [ outer; inside ] in
  let t =
    if w.inner = 1 then outer else O.((outer * Ops.int w.inner) + inside)
  in
  let memory = buffer 0 w.cells in
  let cells effects = Ops.after memory (loops @ effects) in
  let at slot = Ops.index (buffer ~dtype:Int32 slot n) [ t ] in
  let sum = add_all (List.init w.loads (fun k -> read (first_load + k) n t)) in
  let sum =
    if w.reads_first then Ops.add sum (Ops.index memory [ Ops.int 0 ]) else sum
  in
  let cell effects = Ops.index (cells effects) [ at place_slot ] in
  let one =
    Ops.store (cell []) (if w.reads_before then Ops.sub sum (cell []) else sum)
  in
  let found =
    let x = cell [ one ] in
    Ops.store (Ops.index (buffer found_slot n) [ t ]) (Ops.add x x)
  in
  let found = if w.reads_after then [ found ] else [] in
  let two =
    let at = Ops.index (cells (one :: found)) [ at again_slot ] in
    Ops.store at (Ops.add sum (Ops.float ~dtype:f32 1.))
  in
  let two = if w.stores_twice then [ two ] else [] in
  of_effects [ Ops.end_ (Ops.group ((one :: found) @ two)) loops ]

let inputs w =
  let place, again, cells, loads = arguments w in
  let ints = Array.map (fun p -> `Int (Bigint.of_int p)) in
  let floats = Array.map (fun x -> `Float x) in
  [
    (0, floats cells);
    (found_slot, floats (Array.make (points w) 0.));
    (place_slot, ints place);
    (again_slot, ints again);
  ]
  @ List.mapi (fun k x -> (first_load + k, floats x)) loads

(* The contents after [run], of the cells and of what the trips find. *)
let run_toy ren w =
  let inputs = inputs w in
  let after slot = Array.copy (List.assoc slot inputs) in
  let cells = after 0 and found = after found_slot in
  let store (s : Toy.store) =
    (if s.slot = 0 then cells else found).(s.element) <- s.value
  in
  let lines = Ops.src (Ops.nth (Codegen.linearize (storing_kernel w) ren) 1) in
  List.iter store (Toy.run ~inputs lines);
  (cells, found)

(* As [run_toy], in NVIDIA's instructions on the first of its GPUs. *)
let run_on_card w =
  let card = Vendor.machine "CUDA" ~widths:[] ~threads:[] in
  let ren = card.renderer () and inputs = inputs w in
  let prg = Codegen.compile (Codegen.linearize (storing_kernel w) ren) ren in
  let after = card.run prg inputs in
  let of_slot slot =
    match List.assoc_opt slot after with
    | Some values -> values
    | None -> List.assoc slot inputs
  in
  (of_slot 0, of_slot found_slot)

let agrees w (cells, found) =
  let held, finds = in_turn w in
  let floats = Array.map (fun x -> `Float x) in
  equal ~msg:"cells" (array Dtypes.value) (floats held) cells;
  equal ~msg:"found" (array Dtypes.value) (floats finds) found

let cover_storing w =
  let joined =
    lowered gpu (storing_kernel w) != lowered one_by_one (storing_kernel w)
  in
  let place, _, _, _ = arguments w in
  let repeats =
    Array.exists2 ( = )
      (Array.sub place 0 (Array.length place - 1))
      (Array.sub place 1 (Array.length place - 1))
  in
  cover "a place stored by a trip and by the next"
    (joined && repeats && not w.stores_twice);
  cover "a store read back in the trip" (joined && w.reads_after);
  cover "two stores in a trip" (joined && w.stores_twice);
  cover "a cell a trip" (joined && w.apart);
  cover "a loop inside a loop" (joined && w.inner > 1)

(* {!Order.check} can't hold this: a load of a parameter that lost its order
   after a store looks like one meant to come before it. *)
let stores_in_turn =
  prop "stores what its trips store in turn, at places from memory" ~count:200
    storing (fun w ->
      cover_storing w;
      agrees w (run_toy one_by_one w);
      agrees w (run_toy gpu w))

let in_turn_on_card =
  prop "stores what its trips store in turn on an NVIDIA GPU" ~count:40 storing
    (fun w ->
      cover_storing w;
      agrees w (run_on_card w))

(* Each thread of a workgroup gives the next a value at every trip, through an
   element of shared memory. *)
let through_shared =
  prop "a loop that threads pass values in gives each those of its neighbour"
    (let open Gen in
     pair (of_list [ 2; 4 ]) (int_range 2 12))
    (fun (threads, trips) ->
      let thread = Ops.range ~axis_type:Local (Int threads) [ 1 ] in
      let r = Ops.range ~axis_type:Loop (Int trips) [ 0 ] in
      let shared = Shape.placeholder ~slot:7 ~addrspace:Local [ threads ] f32 in
      let given = read 1 (trips * threads) O.((r * Ops.int threads) + thread) in
      let give =
        Ops.store (Ops.index (Ops.after shared [ r ]) [ thread ]) given
      in
      let next = O.((thread + Ops.int 1) % Ops.int threads) in
      let taken = Ops.index (Ops.after shared [ give ]) [ next ] in
      let own = Ops.index (Ops.after (buffer 0 threads) [ r ]) [ thread ] in
      let step = Ops.store own (Ops.sub taken own) in
      let sink = of_effects [ Ops.end_ (Ops.end_ step [ r ]) [ thread ] ] in
      let value t = Float.of_int ((t * 7 mod 19) - 9) in
      let expected =
        Array.init threads (fun t ->
            let from trip = value ((trip * threads) + ((t + 1) mod threads)) in
            List.fold_left
              (fun own trip -> from trip -. own)
              0. (List.init trips Fun.id))
      in
      let stored ren =
        let lines = Ops.src (Ops.nth (Codegen.linearize sink ren) 1) in
        let given = Array.init (trips * threads) (fun t -> `Float (value t)) in
        let zeros = Array.make threads (`Float 0.) in
        let own = Array.copy zeros in
        List.iter
          (fun (s : Toy.store) -> own.(s.element) <- s.value)
          (Toy.run ~threads ~inputs:[ (0, zeros); (1, given) ] lines);
        own
      in
      let expected = Array.map (fun x -> `Float x) expected in
      equal (array Dtypes.value) expected (stored one_by_one);
      equal (array Dtypes.value) expected (stored gpu))

(* The values of shared memory that a workgroup of [ren]'s declares. *)
let shared_values ren d =
  let sink = Codegen.full_rewrite_to_sink (Reductions.kernel d) ren in
  let shared u = Ops.op u = Op.Buffer && Ops.addrspace u = Some Dtype.Local in
  Ops.toposort ~calls:Skip sink
  |> List.filter shared
  |> List.fold_left (fun n u -> n + Shape.max_numel u) 0

let shares_no_more =
  prop "holds in shared memory what its threads share, once" ~count:40
    (let open Gen in
     let* trips = int_range 1 8 in
     let* threads = of_list [ 2; 4; 8 ] in
     pair (constant threads) (Reductions.around_a_group ~trips ~threads))
    (fun (threads, d) -> equal int threads (shared_values gpu d))

let () =
  exit
  @@ run "Trips"
       [
         counts;
         left_alone;
         branches;
         as_given;
         written_out;
         group "a kernel"
           [
             same_bits;
             stores_in_turn;
             in_turn_on_card;
             through_shared;
             negative_zeros;
             shares_no_more;
           ];
       ]
