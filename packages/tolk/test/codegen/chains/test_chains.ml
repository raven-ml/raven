(* What a kernel computes once its float sums run in blocks. *)

open Windtrap
open Tolk

(* The devices whose last block is padded where the blocks do not divide a
   loop. *)
let gpus =
  let gpu (make, target) =
    (target, make (Kernel_calls.target_of_string target))
  in
  List.map gpu
    [
      (Nvidia.renderer, "CUDA:NVIDIA:sm_89"); (Amd.renderer, "AMD:AMD:gfx1201");
    ]

(* The trips of the loop [k]: two blocks of 256, and 3 trips more. *)
let trips = 515
let k = Ops.range ~axis_type:Loop (Int trips) [ 1 ]
let int32 = Ops.int ~dtype:Int32
let storage slot dt = Shape.param ~shape:[ Int trips ] slot dt
let read slot dt = Ops.load (Ops.index (storage slot dt) [ k ]) []
let store slot dt i v = Ops.store (Ops.index (storage slot dt) [ i ]) v
let over_k op v = Ops.reduce v op [ k ]

(* The float sum that runs in blocks, of the ones the buffer 2 holds. *)
let long_sum = store 0 Float32 (Ops.int 0) (over_k Op.Add (read 2 Float32))

(* What else the loop feeds: an effect on the buffer 1, and the numbers it
   leaves at that buffer's first cells. The buffer 3 holds [-3] at each cell,
   the buffer 1 [9]. *)
let fed =
  let x = read 3 Int32 in
  let first v = store 1 Int32 (Ops.int 0) v in
  let j = Ops.range ~axis_type:Loop (Int 2) [ 2 ] in
  let of_k = Ops.cast k Dtype.Int32 in
  let each v = Ops.end_ v [ k ] in
  [
    ("a maximum", first (over_k Op.Max x), [ -3; 9 ]);
    ("a product", first (over_k Op.Mul Ops.O.(x + int32 4)), [ 1; 9 ]);
    ("an integer sum", first (over_k Op.Add Ops.O.(x + int32 1)), [ -1030; 9 ]);
    ("a count of the trips", first (over_k Op.Add (int32 1)), [ 515; 9 ]);
    ("a sum of the trips", first (over_k Op.Add of_k), [ 132355; 9 ]);
    ( "a maximum of sums",
      first (over_k Op.Max (Ops.reduce x Op.Add [ j ])),
      [ -6; 9 ] );
    ( "a maximum of what a sum over the trips adds to",
      first (over_k Op.Max Ops.O.(x + over_k Op.Add x)),
      [ -1548; 9 ] );
    ( "a sum of maxima",
      first (Ops.reduce (over_k Op.Max x) Op.Add [ j ]),
      [ -6; 9 ] );
    ("a store at each trip's cell", each (store 1 Int32 k (int32 5)), [ 5; 5 ]);
    ("a store of what each trip reads", each (first x), [ -3; 9 ]);
    ("a store of the trip", each (first of_k), [ 514; 9 ]);
  ]

let leaves_padding_out renderer (_, effect_, want) =
  let sink =
    Ops.sink ~kernel:(Ops.kernel_info ~name:"fed" ()) [ long_sum; effect_ ]
  in
  let cells v = Array.make trips v in
  let buffers =
    [
      (0, cells (`Float 0.));
      (1, cells (`Int (Bigint.of_int 9)));
      (2, cells (`Float 1.));
      (3, cells (`Int (Bigint.of_int (-3))));
    ]
  in
  let left = Interpreter.run ~buffers (Chains.nest renderer sink) in
  let firsts slot n = List.init n (Array.get (List.assoc slot left)) in
  equal (list Dtypes.value) [ `Float 515. ] (firsts 0 1);
  equal (list Dtypes.value)
    (List.map (fun n -> `Int (Bigint.of_int n)) want)
    (firsts 1 2)

(* No gate keeps a call from a trip, so the last block runs its 3 trips
   alone. *)
let calls_in_its_trips renderer =
  let set = Ops.sink [ Ops.store (storage 0 Int32) (int32 5) ] in
  let call = Ops.call set [ Ops.index (storage 1 Int32) [ k ] ] in
  let sink =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"calls" ())
      [ long_sum; Ops.end_ call [ k ] ]
  in
  let loop =
    List.find
      (fun u -> Ops.is Op.End u)
      (Ops.toposort ~calls:Skip (Chains.nest renderer sink))
  in
  let calls = Ops.reduce (int32 1) Op.Add (Ops.ended_ranges loop) in
  equal Dtypes.const (`Int (Bigint.of_int trips)) (Interpreter.eval calls)

let () =
  exit
  @@ run "Tolk.Chains"
       [
         group "the trips that pad a block do nothing"
           (List.map
              (fun (name, renderer) ->
                cases
                  ("beside a float sum, on " ^ name)
                  ~id:(fun (name, _, _) -> name)
                  fed
                  (leaves_padding_out renderer))
              gpus
           @ List.map
               (fun (name, renderer) ->
                 test ("a call runs in no such trip, on " ^ name) (fun () ->
                     calls_in_its_trips renderer))
               gpus);
       ]
