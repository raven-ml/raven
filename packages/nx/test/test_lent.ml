(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Functions of several operations over a donated argument cut across devices,
   for which they may run other operations than on the host: it gives the bits a
   live one does. A function that refuses a cut along the first axis, as lexsort
   does, has no row. [test_donate]'s table of cases holds the law on the host,
   for every public function. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype

module Two =
  (val Nx_support.devices [ Nx_support.memory 1; Nx_support.memory 2 ])

type out = Out : ('v, 's, 'd) Nx.t -> out

(* What makes a row's arguments of host values: one cut along its first axis, or
   one whole on each device. *)
type arg = {
  cut : 'v 's. ('v, 's, Nx.host) Nx.t -> ('v, 's, Two.d) Nx.t;
  whole : 'v 's. ('v, 's, Nx.host) Nx.t -> ('v, 's, Two.d) Nx.t;
}

let f32 = Nx.float32
let c64 = Nx.complex64
let fl s xs = Nx.create f32 s xs
let ints s xs = Nx.create Nx.int64 s (Array.map Int64.of_int xs)

let m =
  fl [| 4; 4 |]
    [|
      4.; 1.; 0.5; -2.; 1.; 5.; -1.; 0.25; 0.5; -1.; 6.; 1.5; -2.; 0.25; 1.5; 7.;
    |]

(* Elements whose squares overflow float32. *)
let huge = Nx.mul_s m 1e25

(* Two matrices, cut one to a device. *)
let ms = Nx.stack [ m; Nx.mul_s m 2. ]
let z = Nx.complex c64 ~re:m ~im:(Nx.flip m)
let row = fl [| 4 |] [| 3.; -1.; 2.; 0.5 |]
let unit = fl [| 4 |] [| 0.1; 0.7; 0.4; 0.9 |]
let edges = fl [| 4 |] [| -2.; 0.; 1.; 3. |]
let ids = ints [| 4 |] [| 1; 0; 1; 2 |]
let lo = ints [| 2 |] [| 0; 1 |]
let hi = ints [| 2 |] [| 2; 4 |]
let query = Nx.reshape [| 2; 1; 2; 4 |] m

let key { whole; _ } =
  Nx.Rng.of_tensor (whole (Nx.Rng.to_tensor (Nx.Rng.key 7)))

let pair = Nx.Ptree.(pair tensor tensor)
let o x = [ Out x ]
let two (x, y) = [ Out x; Out y ]
let three (x, y, z) = [ Out x; Out y; Out z ]
let shown k = o (Nx.Rng.to_tensor k)

let reductions =
  [
    ("mean", fun { cut; _ } -> o (Nx.mean ~axes:[ 0 ] (cut m)));
    ("var", fun { cut; _ } -> o (Nx.var ~axes:[ 0 ] (cut m)));
    ("var, huge", fun { cut; _ } -> o (Nx.var ~axes:[ 0 ] (cut huge)));
    ("std", fun { cut; _ } -> o (Nx.std ~axes:[ 1 ] (cut m)));
    ("std, huge", fun { cut; _ } -> o (Nx.std ~axes:[ 0 ] (cut huge)));
    ("logmeanexp", fun { cut; _ } -> o (Nx.logmeanexp (cut m)));
    ("array_equal", fun { cut; _ } -> o (Nx.array_equal (cut m) (cut m)));
    ("ewma", fun { cut; _ } -> o (Nx.ewma ~axis:1 ~alpha:0.3 (cut m)));
    ( "associative_scan",
      fun { cut; _ } ->
        o (Nx.associative_scan ~axis:1 Nx.Ptree.tensor Nx.add (cut m)) );
    ("quantile", fun { cut; _ } -> o (Nx.quantile ~axis:1 [| 0.2 |] (cut m)));
    ( "vector_norm",
      fun { cut; _ } -> o (Nx.vector_norm f32 ~axes:[ 0 ] (cut huge)) );
    ("matrix_norm, fro", fun { cut; _ } -> o (Nx.matrix_norm f32 (cut m)));
    ( "matrix_norm, 1",
      fun { cut; _ } -> o (Nx.matrix_norm f32 ~ord:`One (cut m)) );
  ]

let normalisations =
  [
    ( "softmax",
      fun { cut; whole } ->
        o (Nx.softmax ~where:(whole (Nx.greater_s row 0.)) (cut m)) );
    ( "log_softmax",
      fun { cut; whole } ->
        o (Nx.log_softmax ~where:(whole (Nx.greater_s row 0.)) (cut m)) );
    ( "rms_norm",
      fun { cut; whole } -> o (Nx.rms_norm ~scale:(whole row) (cut huge)) );
    ( "standardize",
      fun { cut; whole } ->
        o (Nx.standardize ~scale:(whole row) ~shift:(whole row) (cut huge)) );
  ]

let selections =
  [
    ( "slice, positions",
      fun { cut; whole } ->
        o (Nx.slice [ T (whole ids); T (whole ids) ] (cut m)) );
    ( "set, positions",
      fun { cut; whole } -> o (Nx.set [ A; T (whole ids) ] (cut m) (cut m)) );
    ( "extend, whole",
      fun { cut; _ } -> o (Nx.extend `Symmetric_whole (6, 7) (cut m)) );
    ( "extend, antisymmetric",
      fun { cut; _ } -> o (Nx.extend `Antisymmetric_whole (2, 1) (cut m)) );
    ( "extension_index",
      fun { cut; _ } -> o (Nx.extension_index `Replicate 3 (cut ids)) );
    ( "combine_patches",
      fun { cut; _ } ->
        let kernel_size = [| 2; 2 |] in
        let p = Nx.extract_patches ~kernel_size ms in
        o (Nx.combine_patches ~output_size:[| 4; 4 |] ~kernel_size (cut p)) );
    ("argwhere", fun { cut; _ } -> o (Nx.argwhere (cut m)));
    ("positions", fun { cut; _ } -> o (Nx.positions ~size:3 (cut ids)));
    ("extract", fun { cut; _ } -> o (Nx.extract ~size:3 (cut row) (cut row)));
    ( "searchsorted",
      fun { cut; whole } ->
        o (Nx.searchsorted ~side:`Left (whole edges) (cut m)) );
    ( "searchsorted_along_axis",
      fun { cut; _ } ->
        o (Nx.searchsorted_along_axis ~axis:1 ~side:`Left (cut m) (cut m)) );
    ( "inverse_cdf",
      fun { cut; whole } -> o (Nx.inverse_cdf (whole unit) (cut unit)) );
    ( "histogram",
      fun { cut; whole } -> o (Nx.histogram [ (whole edges, cut m) ]) );
    ( "weighted_histogram",
      fun { cut; whole } ->
        o (Nx.weighted_histogram ~weights:(cut m) [ (whole edges, cut m) ]) );
  ]

let products =
  [
    ( "einsum",
      fun { cut; whole } ->
        let chain = Nx.Pattern.v "i j, j k, k l -> i l | j k" in
        o (Nx.einsum chain [ cut m; whole m; whole m ]) );
    ( "multi_dot",
      fun { cut; whole } -> o (Nx.multi_dot [ cut m; whole m; whole row ]) );
    ("vdot", fun { cut; _ } -> o (Nx.vdot (cut z) (cut z)));
    ("vecdot", fun { cut; _ } -> o (Nx.vecdot (cut z) (cut z)));
    ("matrix_power", fun { cut; _ } -> o (Nx.matrix_power (cut ms) (-3)));
    ( "attention",
      fun { cut; _ } ->
        let kv = Nx.Dense { k = cut query; v = cut query } in
        let lengths = cut (ints [| 2 |] [| 1; 2 |]) in
        two (Nx.attention ~acc:f32 ~lengths ~mask:Nx.causal ~kv (cut query)) );
    (* A pool cut along its pages is read by a gather. *)
    ( "attention, paged",
      fun { cut; whole } ->
        let table = whole (ints [| 2; 2 |] [| 1; 0; 0; 1 |]) in
        let kv =
          Nx.Paged { k = cut query; v = cut query; table; rows = None }
        in
        two (Nx.attention ~acc:f32 ~kv (whole query)) );
    ( "attention, paged by rows",
      fun { cut; whole } ->
        let table = whole (ints [| 2; 2 |] [| 1; 0; 0; 1 |]) in
        let rows = Some (whole (ints [| 2 |] [| 1; 0 |])) in
        let kv = Nx.Paged { k = cut query; v = cut query; table; rows } in
        two (Nx.attention ~acc:f32 ~kv (whole query)) );
  ]

let segments =
  [
    ( "reduce_segments",
      fun { cut; _ } -> o (Nx.reduce_segments Add ~segments:3 (cut ids) (cut m))
    );
    ( "map_segments",
      fun { cut; _ } ->
        o (Nx.map_segments ~segments:3 (cut ids) (fun _ x -> x) (cut m)) );
    ( "matmul_segments",
      fun { cut; whole } ->
        let w = whole (Nx.broadcast_to [| 3; 4; 4 |] m) in
        o (Nx.matmul_segments ~init:(cut m) (cut ids) (cut m) w) );
    ( "reduce_ranges",
      fun { cut; whole } ->
        o (Nx.reduce_ranges Add ~lo:(cut lo) ~hi:(cut hi) (whole m)) );
    ( "moments_ranges",
      fun { cut; whole } ->
        two (Nx.moments_ranges ~lo:(cut lo) ~hi:(cut hi) (whole m)) );
  ]

let matrices =
  [
    ("lu", fun { cut; _ } -> three (Nx.lu (cut ms)));
    ("det", fun { cut; _ } -> o (Nx.det (cut ms)));
    ("slogdet", fun { cut; _ } -> two (Nx.slogdet f32 (cut ms)));
    ("inv", fun { cut; _ } -> o (Nx.inv (cut ms)));
    ("solve", fun { cut; _ } -> o (Nx.solve (cut ms) (cut ms)));
    ( "lstsq",
      fun { cut; _ } ->
        let x, res, rank, s = Nx.lstsq f32 (cut ms) (cut ms) in
        [ Out x; Out res; Out rank; Out s ] );
    ("pinv", fun { cut; _ } -> o (Nx.pinv (cut ms)));
    ("matrix_rank", fun { cut; _ } -> o (Nx.matrix_rank (cut ms)));
    ("cond", fun { cut; _ } -> o (Nx.cond f32 ~p:`One (cut ms)));
  ]

let transforms =
  [
    ("ifft", fun { cut; _ } -> o (Nx.ifft ~s:[ 6 ] (cut z)));
    ("irfft", fun { cut; _ } -> o (Nx.irfft f32 (cut z)));
    ("hfft", fun { cut; _ } -> o (Nx.hfft f32 (cut z)));
    ("ihfft", fun { cut; _ } -> o (Nx.ihfft c64 (cut m)));
    ( "zoom_fft",
      fun { cut; _ } -> o (Nx.zoom_fft ~start:0.1 ~step:0.05 5 (cut z)) );
    ("dct", fun { cut; _ } -> o (Nx.dct (cut m)));
    ("idst", fun { cut; _ } -> o (Nx.idst ~type_:Type_4 (cut m)));
    ( "stft",
      fun { cut; whole } -> o (Nx.stft c64 ~window:4 ~win:(whole unit) (cut m))
    );
    ( "istft",
      fun { cut; whole } ->
        let s = Nx.stft c64 ~window:4 ~win:unit m in
        o (Nx.istft f32 ~window:4 ~win:(whole unit) (cut s)) );
  ]

let structures =
  [
    ( "Ptree.dot",
      fun { cut; _ } ->
        o (Nx.Ptree.dot pair f32 (cut m, cut row) (cut m, cut row)) );
    ( "Ptree.norm",
      fun { cut; _ } -> o (Nx.Ptree.norm pair f32 (cut m, cut huge)) );
    ( "Ptree.scale",
      fun { cut; whole } ->
        two (Nx.Ptree.scale pair (whole (Nx.scalar f32 2.)) (cut m, cut row)) );
    ( "Ptree.axpy",
      fun { cut; whole } ->
        let k = whole (Nx.scalar f32 2.) in
        two (Nx.Ptree.axpy pair k (cut m, cut row) (cut m, cut row)) );
    ( "Ptree.stack, one value at two paths",
      fun { cut; _ } ->
        let x = cut m in
        two (Nx.Ptree.stack pair [ (x, x) ]) );
  ]

let draws =
  [
    ( "Rng.fold_in_tensor",
      fun ({ cut; _ } as d) -> shown (Nx.Rng.fold_in_tensor (key d) (cut ids))
    );
    ( "Rng.randint",
      fun ({ cut; _ } as d) ->
        let high = cut (Nx.add_s ids 9L) in
        o (Nx.Rng.randint ~key:(key d) ~low:(cut ids) high) );
    ( "Rng.bernoulli",
      fun ({ cut; _ } as d) -> o (Nx.Rng.bernoulli ~key:(key d) (cut unit)) );
    ( "Rng.gamma",
      fun ({ cut; _ } as d) -> o (Nx.Rng.gamma ~key:(key d) (cut unit)) );
    ( "Rng.beta",
      fun ({ cut; _ } as d) ->
        o (Nx.Rng.beta ~key:(key d) (cut unit) (cut unit)) );
    ( "Rng.dirichlet",
      fun ({ cut; _ } as d) ->
        o (Nx.Rng.dirichlet ~key:(key d) (cut (Nx.abs m))) );
    ( "Rng.von_mises",
      fun ({ cut; _ } as d) -> o (Nx.Rng.von_mises ~key:(key d) (cut unit)) );
    ( "Rng.poisson",
      fun ({ cut; _ } as d) -> o (Nx.Rng.poisson ~key:(key d) (cut unit)) );
    ( "Rng.binomial",
      fun ({ cut; _ } as d) ->
        let n = cut (Nx.cast Nx.int32 (Nx.add_s ids 40L)) in
        o (Nx.Rng.binomial ~key:(key d) n (cut unit)) );
    ( "Rng.truncated_normal",
      fun ({ cut; _ } as d) ->
        let high = cut (Nx.add_s edges 1.) in
        o (Nx.Rng.truncated_normal ~key:(key d) (cut edges) high) );
    ( "Rng.categorical",
      fun ({ cut; _ } as d) -> o (Nx.Rng.categorical ~key:(key d) (cut m)) );
    ( "Rng.permute",
      fun ({ cut; _ } as d) -> o (Nx.Rng.permute ~key:(key d) ~n:9 (cut ids)) );
  ]

let rows =
  List.concat
    [
      reductions;
      normalisations;
      selections;
      products;
      segments;
      matrices;
      transforms;
      structures;
      draws;
    ]

let bits (Out x) =
  let a = Option.get (Nx.Repr.array ~by:"test" (Nx.place Nx.Host.on x)) in
  (D.name (A.dtype a), Nx.shape x, Nx_support.bytes a)

let bits_of row arg = List.map bits (row arg)
let on_two x = Nx.place (Nx.Placement.on Two.v) x
let cut x = Nx.place (Two.split ~axis:0) x
let live = { cut; whole = on_two }

(* Each donated value has memory of its own, which a consumer may free: a live
   value or a view over a handle's memory would keep it. *)
let donated =
  {
    cut = (fun x -> Nx.donate (Nx.copy (cut x)));
    whole = (fun x -> Nx.donate (Nx.copy (on_two x)));
  }

let test_donated (_, row) =
  equal
    (list (triple string (array int) (array int)))
    (bits_of row live) (bits_of row donated)

let () =
  exit
  @@ run "nx lent"
       [
         cases ~id:fst "a donated argument cut across devices" rows test_donated;
       ]
