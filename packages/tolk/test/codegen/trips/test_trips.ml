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
let buffer slot n = Shape.param ~shape:[ Int n ] slot f32
let read slot n i = Ops.index (buffer slot n) [ i ]

(* The kernel that stores [values], each at its place in argument 0. *)
let kernel values =
  let out = buffer 0 (List.length values) in
  let store k v = Ops.store (Ops.index out [ Ops.int k ]) v in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"test" ~opts_to_apply:[] ())
    (List.mapi store values)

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
  lanes_of_products trip trip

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

(* A sum whose trips each add what they load to one element of memory. *)
let storing =
  let x = read 1 100 i and total = read 2 1 (Ops.int 0) in
  let stored = Ops.store total (Ops.add total x) in
  (kernel [ sum (Ops.after x [ stored ]) i ], i)

(* A sum of loads in one loop with a store of each load. *)
let beside_a_store =
  let x = read 1 100 i in
  let copy = Ops.store (Ops.index (buffer 2 100) [ i ]) x in
  let sink = kernel [ sum x i ] in
  (Ops.replace sink ~src:(Ops.end_ copy [ i ] :: Ops.src sink), i)

(* Two sums of one loop, of a load and, listed after, of a sum of [n] loads. *)
let beside n =
  let sink, i, _ = nested n in
  let stored = Ops.src (Ops.nth sink 0) in
  (kernel [ sum (read 2 100 i) i; List.nth stored 1 ], i)

(* A sum of 64 loads in each of [n] threads. *)
let in_threads n =
  let thread = Ops.range ~axis_type:Global (Int n) [ 1 ] in
  let r = loop 64 0 in
  let x = read 1 (64 * n) O.((thread * Ops.int 64) + r) in
  let out = Ops.index (buffer 0 n) [ thread ] in
  let store = Ops.end_ (Ops.store out (sum x r)) [ thread ] in
  (Ops.sink ~kernel:(Ops.kernel_info ()) [ store ], r)

(* A sum of [n] trips, each of [shared] loads from a workgroup's memory and
   [global] from global memory, in each of [threads] threads. *)
let from_shared ~threads ~global ~shared n =
  let thread = Ops.range ~axis_type:Global (Int threads) [ 1 ] in
  let r = loop n 0 in
  let group k =
    Ops.index (Shape.placeholder ~slot:k ~addrspace:Local [ n ] f32) [ r ]
  in
  let x =
    List.init shared group @ List.init global (fun k -> read (k + 1) n r)
  in
  let out = Ops.index (buffer 0 threads) [ thread ] in
  let store = Ops.end_ (Ops.store out (sum (add_all x) r)) [ thread ] in
  (Ops.sink ~kernel:(Ops.kernel_info ()) [ store ], r)

let around n =
  let sink, i, _ = nested n in
  (sink, i)

let inside n =
  let sink, _, j = nested n in
  (sink, j)

(* The trips left of the loop [r] in [sink] with trips run as one, if it is
   left. *)
let trips_left sink r =
  let same u = Ops.is Op.Range u && Ops.axis_id u = Ops.axis_id r in
  Trips.run_together (Fun.const 0) gpu sink
  |> Ops.toposort ~calls:Skip |> List.find_opt same
  |> Option.map (fun u -> Shape.to_z (Ops.nth u 0) |> Bigint.to_int)

let counts =
  cases "leaves a loop"
    ~id:(fun (id, _, _) -> id)
    [
      ("128 trips of 4096 with a load each", trips_of 4096, Some 128);
      ("1 of 37, 5 being written out", trips_of 37, Some 1);
      ("none of 32", trips_of 32, None);
      ("none of 3", trips_of 3, None);
      ("10 of 100 with 3 loads each", loads 3, Some 10);
      ("25 of 100 with 8, read by lanes of their products", of_loads, Some 25);
      ("none of 4 inside another", inside 4, None);
      ("12 of 100 around those 4", around 4, Some 12);
      ("16 of 100 around those 4, beside a load", beside 4, Some 16);
      ("100 around a loop that is left", around 64, Some 100);
      ("50 where 250 sums leave 5 registers to trips of 2", sums 250, Some 50);
      ("8 of 64 in 65536 threads", in_threads 65536, Some 8);
      ("4 of 64 in 16384", in_threads 16384, Some 4);
    ]
    (fun (_, (sink, r), expected) ->
      equal (option int) expected (trips_left sink r))

(* 65536 threads each keep 8 loads of global memory in flight, and 16384 keep
   16. *)
let by_memory =
  prop "joins 32 loads of shared memory, or those global memory keeps in flight"
    (let open Gen in
     quad
       (of_list [ 16384; 65536 ])
       (int_range 0 2) (int_range 1 20) (int_range 2 100))
    (fun (threads, global, shared, n) ->
      let in_flight = if threads = 16384 then 16 else 8 in
      let most = if global = 0 then 32 else in_flight in
      let k = max 1 (min n (most / (global + shared))) in
      let left = if k = n then None else Some (n / k) in
      cover "shared memory alone, past what global memory keeps"
        (global = 0 && k > 1 && k * shared > in_flight);
      cover "global memory beside it" (global > 0 && k > 1);
      cover "no two trips" (k = 1);
      let sink, r = from_shared ~threads ~global ~shared n in
      equal (option int) left (trips_left sink r))

let left_alone =
  cases "leaves a kernel as it is"
    ~id:(fun (id, _, _) -> id)
    [
      ("whose loop has 17 loads a trip", gpu, fst (loads 17));
      ("whose loop loads nothing", gpu, kernel [ sum (Ops.cast i Float32) i ]);
      ("whose loop takes lanes of what it computes", gpu, of_trips);
      ("whose loop repeats another", gpu, repeating);
      ("whose loop stores", gpu, fst storing);
      ("whose loop stores what it adds", gpu, fst beside_a_store);
      ("whose loop's size the launch gives", gpu, fst unknown);
      ("whose loop is around such a loop", gpu, fst around_unknown);
      ("whose 253 sums leave 2 registers", gpu, fst (sums 253));
      ("in C", in_c, fst (trips_of 4096));
      ( "where the instructions do not say that threads wait",
        one_by_one,
        fst (trips_of 4096) );
    ]
    (fun (_, ren, sink) ->
      equal uop sink (Trips.run_together (Fun.const 0) ren sink))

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
        let sink = Own_ranges.give (Reductions.kernel d) in
        Trips.run_together (Fun.const 0) ren sink
        |> Ops.toposort ~calls:Skip
        |> List.filter (fun u ->
            Ops.is Op.Reduce u && List.tl (Ops.src u) <> [])
        |> List.length
      in
      Reductions.cover_shapes d;
      cover "trips run as one" (loops gpu < loops one_by_one);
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
         by_memory;
         left_alone;
         written_out;
         group "a kernel" [ same_bits; negative_zeros; shares_no_more ];
       ]
