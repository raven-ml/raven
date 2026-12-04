(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Kaun
module T = Nx.Ptree

let f32 = Nx.float32
let f64 = Nx.float64

type dtype = Dtype : (float, 'b) Nx.dtype -> dtype

let dtypes =
  Nx.
    [
      Dtype float64;
      Dtype float32;
      Dtype float16;
      Dtype bfloat16;
      Dtype float8_e4m3fn;
      Dtype float8_e5m2;
      Dtype float4_e2m1fn;
    ]

(* A matrix's dtype and an adapter's, the first exact into the second. *)
type pair = Pair : (float, 'b) Nx.dtype * (float, 'c) Nx.dtype -> pair

let pair_name (Pair (w, l)) =
  Printf.sprintf "%s matrix, %s adapter" (Nx.Dtype.name w) (Nx.Dtype.name l)

let same (Pair (w, l)) = Nx.Dtype.equal w l

(* Each matrix dtype as often as the others, then one of the adapter dtypes it
   is exact into. *)
let dtype_pair =
  let open Gen in
  let* (Dtype w) = of_list dtypes in
  let into =
    List.filter_map
      (fun (Dtype l) -> if Nx.Dtype.exact w l then Some (Pair (w, l)) else None)
      dtypes
  in
  of_list into

let cover_pairs p =
  List.iter
    (fun (Dtype d) ->
      let (Pair (w, _)) = p in
      cover ("a " ^ Nx.Dtype.name d ^ " matrix") (Nx.Dtype.equal d w))
    dtypes;
  cover "the adapter's dtype is the matrix's" (same p);
  cover "the adapter's dtype is wider" (not (same p))

let floats t = Nx.to_array (Nx.cast f64 t)
let of_floats dt shape xs = Nx.cast dt (Nx.create f64 shape xs)
let pp_floats = Format.(pp_print_array ~pp_sep:pp_print_space pp_print_float)
let pp_ints = Format.(pp_print_array ~pp_sep:pp_print_space pp_print_int)
let size = Array.fold_left ( * ) 1

(* Mostly [± m 2^e], [m] 1 or 3, so that sums and products are seldom special,
   and now and then a zero of either sign, NaN, an infinity or any float. A
   dtype without one of them holds what [Nx.cast] makes of it. *)
let element =
  let open Gen in
  let finite =
    let+ negative = bool
    and+ m = of_list [ 1.; 3. ]
    and+ e = int_range (-2) 2 in
    (if negative then -.m else m) *. Float.ldexp 1. e
  in
  frequency
    [
      (24, finite);
      (2, of_list [ 0.; -0. ]);
      (1, of_list [ nan; infinity; neg_infinity ]);
      (1, any_float);
    ]

let finite_element =
  let open Gen in
  let+ negative = bool
  and+ m = of_list [ 1.; 3.; 0. ]
  and+ e = int_range (-2) 2 in
  (if negative then -.m else m) *. Float.ldexp 1. e

let elements n = Gen.array ~size:(Gen.constant n) element
let special v = Float.is_nan v || Float.abs v = infinity
let negative_zero v = 1. /. v = neg_infinity

let pp_scale ppf = function
  | Lora.Alpha a -> Format.fprintf ppf "Alpha %g" a
  | Lora.Rs_alpha a -> Format.fprintf ppf "Rs_alpha %g" a

let scale =
  let open Gen in
  let+ rs = bool and+ alpha = of_list [ 1.; 2.; 0.5; 16.; -3.; 0. ] in
  if rs then Lora.Rs_alpha alpha else Lora.Alpha alpha

(* The multiplier a scale gives a rank, as lora.mli defines it. *)
let multiplier scale r =
  match scale with
  | Lora.Alpha alpha -> alpha /. float_of_int r
  | Lora.Rs_alpha alpha -> alpha /. sqrt (float_of_int r)

(* Device sets

   The host, two software devices and four, minted when a test first needs them.
   The four lie on a mesh of axes [x] and [y], two devices each. *)

type 'd set = {
  on : 'd Nx.Placement.t;
  split : axis:int -> 'd Nx.Placement.t;
  device : int -> 'd Nx.Placement.t;
  grid : 'd Nx.Mesh.t option;
}

type any_set = Set : 'd set -> any_set

let host =
  Set
    {
      on = Nx.Host.on;
      split = (fun ~axis:_ -> Nx.Host.on);
      device = (fun _ -> Nx.Host.on);
      grid = None;
    }

let software names =
  let rigs = List.map (fun n -> Result.get_ok (Rig.software n)) names in
  let (module D) = Nx.devices rigs in
  let device k = Nx.Placement.device D.v (List.nth rigs k) in
  let grid =
    match rigs with
    | [ _; _; _; _ ] -> Some (Nx.Mesh.v D.v [ ("x", 2); ("y", 2) ])
    | _ -> None
  in
  Set { on = D.on; split = D.split; device; grid }

let two = lazy (software [ "kaun-lora-0"; "kaun-lora-1" ])

let four =
  lazy
    (software
       [ "kaun-lora-q0"; "kaun-lora-q1"; "kaun-lora-q2"; "kaun-lora-q3" ])

(* Where a matrix lies: on the host, or on the two devices whole, cut along its
   outputs or cut along its inputs. At [Astray] it is cut along its inputs
   beside a factor [a] that lies whole. On the four devices, at [Both] it is cut
   along its outputs over [x] and its inputs over [y], and at [Partial] it is a
   sum over [x] cut along its inputs over [y]. *)
type where = Host | Whole | Outputs | Inputs | Astray | Both | Partial

let where_name = function
  | Host -> "the host"
  | Whole -> "two devices, whole"
  | Outputs -> "two devices, cut along outputs"
  | Inputs -> "two devices, cut along inputs"
  | Astray -> "two devices, cut along inputs, factor a whole"
  | Both -> "four devices, cut along both axes"
  | Partial -> "four devices, a sum cut along inputs"

let set_of = function
  | Host -> host
  | Whole | Outputs | Inputs | Astray -> Lazy.force two
  | Both | Partial -> Lazy.force four

let grid d = Option.get d.grid

(* The placements of a matrix, of its factors [a] and [b], and of a value along
   its outputs, as a bias. The factors lie as [Lora.make] lays them, except at
   [Astray]: as the matrix along the axis they share, whole along their rank,
   and no sum. *)
let lay d = function
  | Host | Whole -> (d.on, d.on, d.on, d.on)
  | Outputs -> (d.split ~axis:0, d.on, d.split ~axis:0, d.split ~axis:0)
  | Inputs -> (d.split ~axis:1, d.split ~axis:1, d.on, d.on)
  | Astray -> (d.split ~axis:1, d.on, d.on, d.on)
  | Both ->
      let at = Nx.Placement.mesh (grid d) in
      ( at [ (0, [ "x" ]); (1, [ "y" ]) ],
        at [ (1, [ "y" ]) ],
        at [ (0, [ "x" ]) ],
        at [ (0, [ "x" ]) ] )
  | Partial ->
      let g = grid d in
      ( Nx.Placement.partial g [ "x" ] [ (1, [ "y" ]) ],
        Nx.Placement.mesh g [ (1, [ "y" ]) ],
        d.on,
        d.on )

(* Where an input cut along its inputs, its axis [axis], lies beside a matrix
   that lies as [where] says. *)
let inputs_cut d where ~axis =
  match where with
  | Both | Partial -> Nx.Placement.mesh (grid d) [ (axis, [ "y" ]) ]
  | Host | Whole | Outputs | Inputs | Astray -> d.split ~axis

(* On the host a law covers every dtype, and on devices, drawing from a few
   dtypes, every way its matrix lies among [wheres]. *)
let cover_case ~wheres dtypes where =
  match wheres with
  | [ Host ] -> cover_pairs dtypes
  | wheres ->
      List.iter (fun v -> cover ("on " ^ where_name v) (v = where)) wheres

let as_made = [ Whole; Outputs; Inputs; Both; Partial ]
let on_devices = as_made @ [ Astray ]

let few_pairs =
  Gen.of_list [ Pair (f64, f64); Pair (f32, f32); Pair (Nx.bfloat16, f32) ]

(* A witness for placements of one set: each set has its own brand. *)
let placement () =
  Testable.make ~pp:Nx.Placement.pp ~equal:(fun a b -> Nx.Placement.equal a b)

(* A tensor as where it lies, its shape and its elements' bits, a sum over
   devices closed. *)
let placed () = pair (placement ()) (pair (array int) (array float_exact))
let closed y = Nx.place (Nx.Placement.closed (Nx.placement y)) y
let at_value y = (Nx.placement y, (Nx.shape y, floats (closed y)))
let value = pair (array int) (array float_exact)
let value_of y = (Nx.shape y, floats (closed y))

(* Structures *)

(* The adapters of a structure, as lora.mli's preamble writes them. *)
module Adapters (M : T.S) = struct
  type ('a, 'd) t = (('a, 'd) Lora.t option, 'd) M.t

  let walk c x = Nx.Ptree.Walk.(under M.walk (option Lora.walk)) c x
end

module Linear_adapters = Adapters (Linear)

(* One matrix as a structure, its path the root. *)
module Matrix = struct
  type ('a, _) t = 'a

  let walk c x = Nx.Ptree.Walk.leaf c x
end

(* A table read as rows and as a tied head, between two linear layers:
   parameters [tok.table], [l1.w], [l1.b] and [l2.w], in walk order. *)
module Model = struct
  type ('a, 'd) t = {
    tok : ('a, 'd) Embedding.t;
    l1 : ('a, 'd) Linear.t;
    l2 : ('a, 'd) Linear.t;
  }

  let walk c { tok; l1; l2 } =
    let open Nx.Ptree.Walk in
    let tok = field c "tok" Embedding.walk tok in
    let l1 = field c "l1" Linear.walk l1 in
    let l2 = field c "l2" Linear.walk l2 in
    { tok; l1; l2 }

  let apply p ids =
    let h = Embedding.apply p.tok ids in
    let h = Nx.tanh (Linear.apply p.l1 h) in
    let h = Linear.apply p.l2 h in
    Linear.apply { Linear.w = p.tok.Embedding.table; b = None } h
end

module Model_adapters = Adapters (Model)

(* The layer [{ w; b }] adapted by [l] at its matrix. *)
let adapted_layer ~scale ?dropout (p0 : _ Linear.t) l =
  let ads = { Linear.w = Some l; b = Option.map (fun _ -> None) p0.b } in
  Lora.adapted (module Linear) ~scale ?dropout p0 ads

let adapted_table ~scale ?dropout table l =
  Lora.adapted
    (module Embedding)
    ~scale ?dropout { Embedding.table }
    { Embedding.table = Some l }

(* Reads *)

(* How an input's elements are stored: in order, as a view of negative stride
   along the inputs, or as one row broadcast to the batch. *)
type view = Stored | Flipped | Broadcast

type read = {
  dtypes : pair;
  where : where;
  rank : int;
  outputs : int;
  inputs : int;
  batch : int array;
  view : view;
  x_cut : bool;
  sum : bool option;
  scale : Lora.scale;
  w : float array;
  bias : float array option;
  a : float array;
  b : float array;
  x : float array;
}

let pp_read ppf c =
  Format.fprintf ppf
    "@[<v>%s, %s, rank %d, outputs %d, inputs %d, batch [%a], %s, x cut %b, \
     sum %s, %a@,\
     w [%a]@,\
     bias %a@,\
     a [%a]@,\
     b [%a]@,\
     x [%a]@]"
    (pair_name c.dtypes) (where_name c.where) c.rank c.outputs c.inputs pp_ints
    c.batch
    (match c.view with
    | Stored -> "stored"
    | Flipped -> "flipped"
    | Broadcast -> "broadcast")
    c.x_cut
    (match c.sum with None -> "None" | Some b -> string_of_bool b)
    pp_scale c.scale pp_floats c.w
    (Format.pp_print_option
       ~none:(fun ppf () -> Format.pp_print_string ppf "None")
       (fun ppf b -> Format.fprintf ppf "[%a]" pp_floats b))
    c.bias pp_floats c.a pp_floats c.b pp_floats c.x

let read ~wheres ~dtypes =
  let open Gen in
  with_pp pp_read
  @@ let* dtypes = dtypes
     and+ where = of_list wheres
     and+ rank = int_range 1 3
     and+ outputs = int_range 1 4
     and+ view = of_list [ Stored; Stored; Flipped; Broadcast ]
     and+ cut = bool
     and+ sum = of_list [ None; Some false; Some true ]
     and+ scale = scale
     and+ bias = bool in
     (* A flipped input has elements to reverse and a broadcast one rows to
        repeat, so that one case in four is each of the two. *)
     let* inputs = int_range (if view = Flipped then 2 else 1) 4
     and+ batch =
       match view with
       | Stored -> array ~size:(int_range 0 3) (int_range 0 3)
       | Flipped -> array ~size:(int_range 0 3) (int_range 1 3)
       | Broadcast -> array ~size:(int_range 1 3) (int_range 2 3)
     in
     (* An input is cut along its inputs only beside a matrix that is whole or
        cut along its own, and nx flips no value along an axis devices cut. *)
     let x_cut = cut && view = Stored && where <> Host && where <> Outputs in
     let+ w = elements (outputs * inputs)
     and+ bias =
       if bias then map Option.some (elements outputs) else constant None
     and+ a = elements (rank * inputs)
     and+ b = elements (outputs * rank)
     and+ x =
       (* A broadcast input stores one row. *)
       elements ((if view = Broadcast then 1 else size batch) * inputs)
     in
     {
       dtypes;
       where;
       rank;
       outputs;
       inputs;
       batch;
       view;
       x_cut;
       sum;
       scale;
       w;
       bias;
       a;
       b;
       x;
     }

(* The case's input at [dt], on [d]. *)
let input d dt c =
  let lead = Array.length c.batch in
  let shape = Array.append c.batch [| c.inputs |] in
  let at = if c.x_cut then inputs_cut d c.where ~axis:lead else d.on in
  match c.view with
  | Stored -> Nx.place at (of_floats dt shape c.x)
  | Flipped -> Nx.flip ~axes:[ lead ] (Nx.place at (of_floats dt shape c.x))
  | Broadcast ->
      Nx.broadcast_to shape (Nx.place at (of_floats dt [| c.inputs |] c.x))

(* The case's layer and adapter, lying on [d] as [c.where] says. *)
let layer d wt lt c =
  let w_at, a_at, b_at, bias_at = lay d c.where in
  let m = c.outputs and n = c.inputs and r = c.rank in
  let p0 =
    {
      Linear.w = Nx.place w_at (of_floats wt [| m; n |] c.w);
      b = Option.map (fun b -> Nx.place bias_at (of_floats wt [| m |] b)) c.bias;
    }
  in
  let l =
    {
      Lora.a = Nx.place a_at (of_floats lt [| r; n |] c.a);
      b = Nx.place b_at (of_floats lt [| m; r |] c.b);
    }
  in
  (p0, l)

let cover_read ~wheres c =
  let lead = Array.length c.batch in
  cover_case ~wheres c.dtypes c.where;
  cover "x is 1-d" (lead = 0);
  cover "x is 4-d" (lead = 3);
  cover "a zero-size batch" (Array.exists (( = ) 0) c.batch);
  cover "a bias" (c.bias <> None);
  cover "no bias" (c.bias = None);
  cover "~sum:true" (c.sum = Some true);
  cover "no ?sum" (c.sum = None);
  cover "a strided x" (c.view = Flipped && size c.batch > 0 && c.inputs > 1);
  cover "a broadcast x" (c.view = Broadcast && size c.batch > 1);
  cover "a NaN or an infinity"
    (List.exists (Array.exists special) [ c.w; c.a; c.b; c.x ]);
  cover "a -0."
    (List.exists (Array.exists negative_zero) [ c.w; c.a; c.b; c.x ])

let law_linear ~wheres c =
  let (Set d) = set_of c.where in
  let (Pair (wt, lt)) = c.dtypes in
  let p0, l = layer d wt lt c in
  let x = input d wt c in
  let p = adapted_layer ~scale:c.scale p0 l in
  cover_read ~wheres c;
  let read = Linear.apply ?sum:c.sum p0 x in
  let at = Nx.placement read in
  if wheres <> [ Host ] then (
    cover "x is cut along its inputs" c.x_cut;
    cover "the matrix's read is a sum over devices"
      (not (Nx.Placement.equal (Nx.Placement.closed at) at)));
  equal (placed ())
    (at_value (Nx.add read (Nx.cast wt (Lora.apply ~scale:c.scale l x))))
    (at_value (Linear.apply ?sum:c.sum p x))

(* Tables *)

type rows = {
  dtypes : pair;
  where : where;
  rank : int;
  vocab : int;
  dim : int;
  shape : int array;
  ids : int64 array;
  scale : Lora.scale;
  dropout : float option;
  table : float array;
  a : float array;
  b : float array;
}

let pp_rows ppf c =
  Format.fprintf ppf
    "@[<v>%s, %s, rank %d, vocab %d, dim %d, %a, dropout %a@,\
     ids [%a] [%a]@,\
     table [%a]@,\
     a [%a]@,\
     b [%a]@]"
    (pair_name c.dtypes) (where_name c.where) c.rank c.vocab c.dim pp_scale
    c.scale
    Format.(pp_print_option pp_print_float)
    c.dropout pp_ints c.shape
    Format.(
      pp_print_array ~pp_sep:pp_print_space (fun ppf i -> fprintf ppf "%LdL" i))
    c.ids pp_floats c.table pp_floats c.a pp_floats c.b

(* An id near [0, vocab), or anywhere among the int64s. *)
let id ~vocab =
  Gen.frequency
    [ (6, Gen.int64_range (-1L) (Int64.of_int vocab)); (1, Gen.int64) ]

let rows ~wheres ~dtypes =
  let open Gen in
  with_pp pp_rows
  @@ let* dtypes = dtypes
     and+ where = of_list wheres
     and+ rank = int_range 1 3
     and+ vocab = int_range 1 5
     and+ dim = int_range 1 4
     and+ shape = array ~size:(int_range 0 3) (int_range 0 3)
     and+ scale = scale
     and+ dropout = option (of_list [ 0.; 0.5 ]) in
     let+ ids = array ~size:(constant (size shape)) (id ~vocab)
     and+ table = elements (vocab * dim)
     and+ a = elements (rank * dim)
     and+ b = elements (vocab * rank) in
     {
       dtypes;
       where;
       rank;
       vocab;
       dim;
       shape;
       ids;
       scale;
       dropout;
       table;
       a;
       b;
     }

let law_rows ~wheres c =
  let (Set d) = set_of c.where in
  let (Pair (wt, lt)) = c.dtypes in
  let table_at, a_at, b_at, _ = lay d c.where in
  let table = Nx.place table_at (of_floats wt [| c.vocab; c.dim |] c.table) in
  let l =
    {
      Lora.a = Nx.place a_at (of_floats lt [| c.rank; c.dim |] c.a);
      b = Nx.place b_at (of_floats lt [| c.vocab; c.rank |] c.b);
    }
  in
  let ids = Nx.place d.on (Nx.create Nx.int64 c.shape c.ids) in
  let dropout =
    Option.map (fun rate -> (rate, Nx.Rng.place d.on (Nx.Rng.key 3))) c.dropout
  in
  let p = adapted_table ~scale:c.scale ?dropout table l in
  cover_case ~wheres c.dtypes c.where;
  cover "a scalar id" (c.shape = [||]);
  cover "ids of rank 3" (Array.length c.shape = 3);
  cover "no id" (Array.length c.ids = 0);
  cover "an id outside the table"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int c.vocab) c.ids);
  cover "a dropout, which a table does not read" (c.dropout <> None);
  let s = multiplier c.scale c.rank in
  let update = Nx.matmul (Nx.mul_s (Nx.take ~axis:0 ids l.b) s) l.a in
  equal (placed ())
    (at_value (Nx.add (Embedding.apply { table } ids) (Nx.cast wt update)))
    (at_value (Embedding.apply p ids))

(* Dropout

   A model of fixed extents, every matrix adapted at rank 2: the tied head reads
   parameter 0, [l1] parameter 1 and [l2] parameter 3. *)

type dropped = {
  dtypes : pair;
  where : where;
  rate : float;
  seed : int;
  scale : Lora.scale;
  rows : int;
  values : float array;
}

let pp_dropped ppf c =
  Format.fprintf ppf "@[<v>%s, %s, rate %g, seed %d, %a, rows %d@,[%a]@]"
    (pair_name c.dtypes) (where_name c.where) c.rate c.seed pp_scale c.scale
    c.rows pp_floats c.values

let vocab = 4
and dim = 3
and hidden = 2

(* The elements the model, its adapters and the two inputs of [rows] rows
   take. *)
let model_size rows =
  (vocab * dim) + (hidden * dim) + hidden + (dim * hidden)
  + (2 * (dim + vocab + (dim + hidden) + (hidden + dim)))
  + (rows * (dim + hidden))

let dropped =
  let open Gen in
  with_pp pp_dropped
  @@ let* dtypes = dtype_pair
     and+ where = of_list [ Host; Host; Whole ]
     and+ rate = of_list [ 0.; 0.25; 0.5; 0.875 ]
     and+ seed = int_range 0 1000
     and+ scale = scale
     and+ rows = int_range 0 3 in
     let+ values = elements (model_size rows) in
     { dtypes; where; rate; seed; scale; rows; values }

(* The model, its adapters at rank 2 and two inputs, of [dim] and of [hidden]
   features, their elements taken from [values] in turn, at [d.on]. *)
let model_of d wt lt ~rows values =
  let next = ref 0 in
  let take dt shape =
    let n = size shape in
    let xs = Array.sub values !next n in
    next := !next + n;
    Nx.place d.on (of_floats dt shape xs)
  in
  let table = take wt [| vocab; dim |] in
  let w1 = take wt [| hidden; dim |] in
  let b1 = take wt [| hidden |] in
  let w2 = take wt [| dim; hidden |] in
  let base =
    {
      Model.tok = { Embedding.table };
      l1 = { Linear.w = w1; b = Some b1 };
      l2 = { Linear.w = w2; b = None };
    }
  in
  let factors w =
    let a = take lt [| 2; Nx.dim 1 w |] in
    { Lora.a; b = take lt [| Nx.dim 0 w; 2 |] }
  in
  let lt = factors table in
  let l1 = factors w1 in
  let l2 = factors w2 in
  let x = take wt [| rows; dim |] in
  let y = take wt [| rows; hidden |] in
  (base, (lt, l1, l2), x, y)

let adapters_of (lt, l1, l2) =
  {
    Model.tok = { Embedding.table = Some lt };
    l1 = { Linear.w = Some l1; b = Some None };
    l2 = { Linear.w = Some l2; b = None };
  }

let head (p : _ Model.t) = { Linear.w = p.tok.Embedding.table; b = None }

let law_dropout c =
  let (Set d) = set_of c.where in
  let (Pair (wt, lt)) = c.dtypes in
  let base, ((ltok, l1, l2) as ls), x, y =
    model_of d wt lt ~rows:c.rows c.values
  in
  let key = Nx.Rng.place d.on (Nx.Rng.key c.seed) in
  let p =
    Lora.adapted
      (module Model)
      ~scale:c.scale ~dropout:(c.rate, key) base (adapters_of ls)
  in
  let dropped index x =
    let key = Nx.Rng.fold_in key index in
    Dropout.apply ~rate:c.rate ~training:true ~key x
  in
  let expected index layer l x =
    let term = Lora.apply ~scale:c.scale l (dropped index x) in
    at_value (Nx.add (Linear.apply layer x) (Nx.cast wt term))
  in
  cover_pairs c.dtypes;
  cover "on the host" (c.where = Host);
  cover "on two devices" (c.where = Whole);
  cover "rate 0" (c.rate = 0.);
  cover "a rate that changes the input"
    (floats (dropped 1 x) <> floats x && floats (dropped 3 y) <> floats y);
  cover "a zero-size batch" (c.rows = 0);
  equal ~msg:"the tied head, parameter 0" (placed ())
    (expected 0 (head base) ltok x)
    (at_value (Linear.apply (head p) x));
  equal ~msg:"l1, parameter 1" (placed ()) (expected 1 base.l1 l1 x)
    (at_value (Linear.apply p.l1 x));
  equal ~msg:"l2, parameter 3" (placed ()) (expected 3 base.l2 l2 y)
    (at_value (Linear.apply p.l2 y))

(* Stacks *)

type triple =
  | Triple :
      (float, 'b) Nx.dtype * (float, 'c) Nx.dtype * (float, 'e) Nx.dtype
      -> triple

type stack = {
  dtypes : triple;
  ranks : int * int;
  outputs : int;
  inputs : int;
  scales : Lora.scale * Lora.scale;
  rows : int;
  ids : int64 array;
  values : float array;
}

let pp_stack ppf c =
  let (Triple (w, t1, t2)) = c.dtypes in
  Format.fprintf ppf
    "@[<v>%s matrix, %s then %s adapters, ranks %d and %d, outputs %d, inputs \
     %d, %a then %a, rows %d@,\
     ids [%a]@,\
     [%a]@]"
    (Nx.Dtype.name w) (Nx.Dtype.name t1) (Nx.Dtype.name t2) (fst c.ranks)
    (snd c.ranks) c.outputs c.inputs pp_scale (fst c.scales) pp_scale
    (snd c.scales) c.rows
    Format.(
      pp_print_array ~pp_sep:pp_print_space (fun ppf i -> fprintf ppf "%LdL" i))
    c.ids pp_floats c.values

let stack =
  let open Gen in
  with_pp pp_stack
  @@ let* (Dtype w) = of_list dtypes in
     let into = List.filter (fun (Dtype l) -> Nx.Dtype.exact w l) dtypes in
     let* (Dtype t1) = of_list into
     and+ (Dtype t2) = of_list into
     and+ r1 = int_range 1 3
     and+ r2 = int_range 1 3
     and+ outputs = int_range 1 4
     and+ inputs = int_range 1 4
     and+ scales = Gen.pair scale scale
     and+ rows = int_range 0 3 in
     let n =
       (outputs * inputs) + ((r1 + r2) * (inputs + outputs)) + (rows * inputs)
     in
     let+ ids = array ~size:(int_range 0 4) (id ~vocab:outputs)
     and+ values = elements n in
     {
       dtypes = Triple (w, t1, t2);
       ranks = (r1, r2);
       outputs;
       inputs;
       scales;
       rows;
       ids;
       values;
     }

let law_stack c =
  let (Triple (wt, t1, t2)) = c.dtypes in
  let m = c.outputs and n = c.inputs in
  let r1, r2 = c.ranks and s1, s2 = c.scales in
  let next = ref 0 in
  let take dt shape =
    let k = size shape in
    let xs = Array.sub c.values !next k in
    next := !next + k;
    of_floats dt shape xs
  in
  let w = take wt [| m; n |] in
  let factors dt r =
    let a = take dt [| r; n |] in
    { Lora.a; b = take dt [| m; r |] }
  in
  let l1 = factors t1 r1 in
  let l2 = factors t2 r2 in
  let x = take wt [| c.rows; n |] in
  let ids = Nx.create Nx.int64 [| Array.length c.ids |] c.ids in
  let p0 = { Linear.w; b = None } in
  let p = adapted_layer ~scale:s2 (adapted_layer ~scale:s1 p0 l1) l2 in
  let term scale l = Nx.cast wt (Lora.apply ~scale l x) in
  let update scale r (l : _ Lora.t) =
    let rows = Nx.mul_s (Nx.take ~axis:0 ids l.b) (multiplier scale r) in
    Nx.cast wt (Nx.matmul rows l.a)
  in
  let table = adapted_table ~scale:s2 (adapted_table ~scale:s1 w l1).table l2 in
  cover "two ranks" (r1 <> r2);
  cover "two adapter dtypes" (not (Nx.Dtype.equal t1 t2));
  cover "an id outside the table"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int m) c.ids);
  equal ~msg:"Linear.apply" value
    (value_of (Nx.add (Nx.add (Linear.apply p0 x) (term s1 l1)) (term s2 l2)))
    (value_of (Linear.apply p x));
  equal ~msg:"Embedding.apply" value
    (value_of
       (Nx.add
          (Nx.add (Nx.take ~axis:0 ids w) (update s1 r1 l1))
          (update s2 r2 l2)))
    (value_of (Embedding.apply table ids));
  equal ~msg:"Lora.merged" value
    (value_of (Lora.merge ~scale:s2 l2 (Lora.merge ~scale:s1 l1 w)))
    (value_of (Lora.merged (module Linear) p).w)

(* merged, merge and apply *)

(* A read's case, and the rate of the dropout its model is adapted with. *)
let with_dropout read =
  Gen.(pair read (option (of_list ~pp:Format.pp_print_float [ 0.5; 0. ])))

let law_merged ~wheres ((c : read), rate) =
  let (Set d) = set_of c.where in
  let (Pair (wt, lt)) = c.dtypes in
  let p0, l = layer d wt lt c in
  let dropout =
    Option.map (fun rate -> (rate, Nx.Rng.place d.on (Nx.Rng.key 0))) rate
  in
  let merged =
    Lora.merged (module Linear) (adapted_layer ~scale:c.scale ?dropout p0 l)
  in
  cover_case ~wheres c.dtypes c.where;
  cover "a bias" (c.bias <> None);
  cover "dropout" (rate <> None);
  cover "no dropout" (rate = None);
  equal ~msg:"the matrix" (placed ())
    (at_value (Lora.merge ~scale:c.scale l p0.w))
    (at_value merged.w);
  equal ~msg:"where the merged matrix lies" (placement ()) (Nx.placement p0.w)
    (Nx.placement merged.w);
  satisfies ~msg:"the bias" ~claim:"the model's own" (option pass)
    (fun b ->
      match (b, p0.b) with
      | Some b, Some b0 -> b == b0
      | None, None -> true
      | Some _, None | None, Some _ -> false)
    merged.b

let delta = Nx.Pattern.v "o r, r i -> o i | r"

let law_composed ~wheres (c : read) =
  let (Set d) = set_of c.where in
  let (Pair (wt, lt)) = c.dtypes in
  let p0, l = layer d wt lt c in
  let x = input d wt c in
  let s = multiplier c.scale c.rank in
  cover_read ~wheres c;
  let first = Nx.matmul (Nx.cast lt x) (Nx.transpose l.a) in
  equal ~msg:"apply" (placed ())
    (at_value (Nx.matmul (Nx.mul_s first s) (Nx.transpose l.b)))
    (at_value (Lora.apply ~scale:c.scale l x));
  let init = Nx.cast lt p0.w in
  equal ~msg:"merge" (placed ())
    (at_value (Nx.cast wt (Nx.contract lt ~init delta (Nx.mul_s l.b s) l.a)))
    (at_value (Lora.merge ~scale:c.scale l p0.w))

(* The term and the merged matrix of [a = [[1; 2]]] and [b = [[3]; [4]]] under
   [Alpha 2.], whose multiplier is 2 at rank 1; and of four rows of ones, where
   [Alpha 6.] multiplies by 6 / 4 and [Rs_alpha 6.] by 6 / √4. *)
let test_by_hand () =
  let l =
    {
      Lora.a = Nx.create f32 [| 1; 2 |] [| 1.; 2. |];
      b = Nx.create f32 [| 2; 1 |] [| 3.; 4. |];
    }
  in
  let scale = Lora.Alpha 2. in
  equal ~msg:"apply" value
    ([| 2 |], [| 18.; 24. |])
    (value_of (Lora.apply ~scale l (Nx.create f32 [| 2 |] [| 1.; 1. |])));
  equal ~msg:"merge" value
    ([| 2; 2 |], [| 7.; 12.; 8.; 17. |])
    (value_of
       (Lora.merge ~scale l (Nx.create f32 [| 2; 2 |] [| 1.; 0.; 0.; 1. |])));
  let ones = { Lora.a = Nx.ones f32 [| 4; 1 |]; b = Nx.ones f32 [| 1; 4 |] } in
  let x = Nx.create f32 [| 1 |] [| 2. |] in
  equal ~msg:"Alpha 6. at rank 4" value ([| 1 |], [| 12. |])
    (value_of (Lora.apply ~scale:(Alpha 6.) ones x));
  equal ~msg:"Rs_alpha 6. at rank 4" value ([| 1 |], [| 24. |])
    (value_of (Lora.apply ~scale:(Rs_alpha 6.) ones x));
  (* A multiplier float32 stores as an infinity is finite in float64. *)
  let wide = { Lora.a = Nx.ones f64 [| 1; 1 |]; b = Nx.ones f64 [| 1; 1 |] } in
  equal ~msg:"Alpha 1e39 at float64" value ([| 1 |], [| 2e39 |])
    (value_of
       (Lora.apply ~scale:(Alpha 1e39) wide (Nx.create f64 [| 1 |] [| 2. |])));
  (* Beside a float32 matrix too: with [b] of 2^-130 the term at 2 is 2. *)
  let wide =
    { wide with b = Nx.create f64 [| 1; 1 |] [| Float.ldexp 1. (-130) |] }
  in
  let layer = { Linear.w = Nx.ones f32 [| 1; 1 |]; b = None } in
  let scale = Lora.Alpha (Float.ldexp 1. 130) in
  equal ~msg:"Alpha 2^130, a float32 matrix and a float64 adapter" value
    ([| 1 |], [| 4. |])
    (value_of (Linear.apply (adapted_layer ~scale layer wide) x))

(* Zero b *)

type zero = {
  dtypes : pair;
  rank : int;
  outputs : int;
  inputs : int;
  rows : int;
  scale : Lora.scale;
  negative : bool array;
  ids : int64 array;
  w : float array;
  bias : float array option;
  a : float array;
  x : float array;
}

let pp_zero ppf c =
  Format.fprintf ppf
    "@[<v>%s, rank %d, outputs %d, inputs %d, rows %d, %a@,\
     b's signs [%a]@,\
     ids [%a]@,\
     w [%a]@,\
     bias %a@,\
     a [%a]@,\
     x [%a]@]"
    (pair_name c.dtypes) c.rank c.outputs c.inputs c.rows pp_scale c.scale
    Format.(pp_print_array ~pp_sep:pp_print_space pp_print_bool)
    c.negative
    Format.(
      pp_print_array ~pp_sep:pp_print_space (fun ppf i -> fprintf ppf "%LdL" i))
    c.ids pp_floats c.w
    (Format.pp_print_option
       ~none:(fun ppf () -> Format.pp_print_string ppf "None")
       (fun ppf b -> Format.fprintf ppf "[%a]" pp_floats b))
    c.bias pp_floats c.a pp_floats c.x

let zero =
  let open Gen in
  with_pp pp_zero
  @@ let* dtypes = dtype_pair
     and+ rank = int_range 1 3
     and+ outputs = int_range 1 4
     and+ inputs = int_range 1 4
     and+ rows = int_range 1 3
     and+ scale = scale
     and+ bias = bool in
     let+ negative = array ~size:(constant (outputs * rank)) bool
     and+ ids = array ~size:(int_range 1 4) (id ~vocab:outputs)
     and+ w = elements (outputs * inputs)
     and+ bias =
       if bias then map Option.some (elements outputs) else constant None
     and+ a = array ~size:(constant (rank * inputs)) finite_element
     and+ x = elements (rows * inputs) in
     {
       dtypes;
       rank;
       outputs;
       inputs;
       rows;
       scale;
       negative;
       ids;
       w;
       bias;
       a;
       x;
     }

(* With [b] zero of either sign, the term is [+0.] in each row of [x] whose [s ·
   (x @ aᵀ)] is finite, and the rows are [+0.], [a] and [s] being finite: there
   a read is the matrix's plus [+0.]. *)
let law_zero_b c =
  let (Pair (wt, lt)) = c.dtypes in
  let m = c.outputs and n = c.inputs and r = c.rank in
  let w = of_floats wt [| m; n |] c.w in
  let p0 = { Linear.w; b = Option.map (of_floats wt [| m |]) c.bias } in
  let zeros = Array.map (fun neg -> if neg then -0. else 0.) c.negative in
  let l =
    { Lora.a = of_floats lt [| r; n |] c.a; b = of_floats lt [| m; r |] zeros }
  in
  let x = of_floats wt [| c.rows; n |] c.x in
  let s = multiplier c.scale r in
  let first =
    floats (Nx.mul_s (Nx.matmul (Nx.cast lt x) (Nx.transpose l.a)) s)
  in
  let finite row =
    Array.for_all Float.is_finite (Array.sub first (row * r) r)
  in
  let base = floats (Linear.apply p0 x) in
  let read = floats (Linear.apply (adapted_layer ~scale:c.scale p0 l) x) in
  let promised = Array.mapi (fun k _ -> finite (k / m)) base in
  cover_pairs c.dtypes;
  cover "a -0. in b" (Array.exists Fun.id c.negative);
  cover "a row of x whose s · (x @ aᵀ) is not finite"
    (Array.exists not promised);
  cover "a NaN or an infinity in the matrix's read where the term is +0."
    (Array.exists2 (fun ok y -> ok && special y) promised base);
  equal ~msg:"Linear.apply" (array float_exact)
    (Array.mapi (fun k y -> if promised.(k) then y +. 0. else read.(k)) base)
    read;
  let ids = Nx.create Nx.int64 [| Array.length c.ids |] c.ids in
  let rows = floats (Embedding.apply { table = w } ids) in
  cover "a -0. in the table's rows" (Array.exists negative_zero rows);
  cover "a NaN or an infinity in the table's rows" (Array.exists special rows);
  equal ~msg:"Embedding.apply" (array float_exact)
    (Array.map (fun y -> y +. 0.) rows)
    (floats (Embedding.apply (adapted_table ~scale:c.scale w l) ids))

(* make *)

type made = {
  dtypes : pair;
  extents : int * int * int;
  ranks : int option array;
  others : int option array;
  seed : int;
}

let pp_made ppf c =
  let v, n, h = c.extents in
  let pp_ranks =
    Format.(
      pp_print_array ~pp_sep:pp_print_space
        (pp_print_option
           ~none:(fun ppf () -> pp_print_string ppf "None")
           pp_print_int))
  in
  Format.fprintf ppf
    "%s, vocab %d, dim %d, hidden %d, ranks [%a], others [%a], seed %d"
    (pair_name c.dtypes) v n h pp_ranks c.ranks pp_ranks c.others c.seed

let made ~dtypes =
  let open Gen in
  with_pp pp_made
  @@
  let ranks = array ~size:(constant 3) (option (int_range 1 3)) in
  let+ dtypes = dtypes
  and+ extents = triple (int_range 1 5) (int_range 1 5) (int_range 1 5)
  and+ ranks = ranks
  and+ others = ranks
  and+ seed = int_range 0 1000 in
  { dtypes; extents; ranks; others; seed }

(* A model of zeros: [Lora.make] reads its matrices' shapes, dtype and
   placement. *)
let blank dt (vocab, dim, hidden) =
  {
    Model.tok = { Embedding.table = Nx.zeros dt [| vocab; dim |] };
    l1 =
      {
        Linear.w = Nx.zeros dt [| hidden; dim |];
        b = Some (Nx.zeros dt [| hidden |]);
      };
    l2 = { Linear.w = Nx.zeros dt [| dim; hidden |]; b = None };
  }

(* Ranks for the model's three matrices in walk order, and none for its bias. *)
let ranks_of (ranks : int option array) path =
  match T.Path.segments path with
  | [ Field "tok"; Field "table" ] -> ranks.(0)
  | [ Field "l1"; Field "w" ] -> ranks.(1)
  | [ Field "l2"; Field "w" ] -> ranks.(2)
  | _ -> None

let factors_of (ads : _ Model.t) =
  [| ads.tok.Embedding.table; ads.l1.Linear.w; ads.l2.Linear.w |]

let law_make c =
  let (Pair (wt, lt)) = c.dtypes in
  let base = blank wt c.extents in
  let key = Nx.Rng.key c.seed in
  let make ranks =
    Lora.make (module Model) ~key ~ranks:(ranks_of ranks) lt base
  in
  let ads = make c.ranks in
  let matrices = [| base.tok.table; base.l1.w; base.l2.w |] in
  cover_pairs c.dtypes;
  cover "a matrix without a rank" (Array.exists Option.is_none c.ranks);
  cover "two matrices with ranks"
    (Array.length
       (Array.of_list (List.filter_map Fun.id (Array.to_list c.ranks)))
    >= 2);
  equal ~msg:"the bias" (option (option pass)) (Some None) ads.l1.b;
  Array.iteri
    (fun i (l : _ Lora.t option) ->
      let at = Printf.sprintf "matrix %d: %s" i in
      let m = Nx.dim 0 matrices.(i) and n = Nx.dim 1 matrices.(i) in
      equal
        ~msg:(at "an adapter where ranks gives a rank")
        bool
        (c.ranks.(i) <> None)
        (l <> None);
      match (c.ranks.(i), l) with
      | Some r, Some l ->
          equal ~msg:(at "shapes")
            (pair (array int) (array int))
            ([| r; n |], [| m; r |])
            (Nx.shape l.a, Nx.shape l.b);
          equal ~msg:(at "b") (array float_exact)
            (Array.make (m * r) 0.)
            (floats l.b);
          let bound =
            Nx.item []
              (Nx.cast f64 (Nx.scalar lt (1. /. sqrt (float_of_int n))))
          in
          Array.iter
            (fun v ->
              at_least ~msg:(at "a, from below") float_exact ~than:(-.bound) v;
              less ~msg:(at "a, from above") float_exact ~than:bound v)
            (floats l.a);
          (* The other matrices take the ranks of [others]. *)
          let ranks = Array.copy c.others in
          ranks.(i) <- Some r;
          cover "a draw beside other ranks" (ranks <> c.ranks);
          equal
            ~msg:(at "a, whatever the other ranks")
            (option value)
            (Some (value_of l.a))
            (Option.map
               (fun (l : _ Lora.t) -> value_of l.a)
               (factors_of (make ranks)).(i))
      | _ -> ())
    (factors_of ads)

(* A structure's arrays by path, as shapes and bits. *)
let leaves s x =
  List.rev
    (T.fold s
       (fun path t acc -> (T.Path.to_string path, value_of t) :: acc)
       x [])

let law_init c =
  let (Pair (wt, _)) = c.dtypes in
  let base = blank wt c.extents in
  let key = Nx.Rng.key c.seed and ranks = ranks_of c.ranks in
  let s : _ T.t = T.instantiate (module Model_adapters) in
  cover "an adapter" (Array.exists Option.is_some c.ranks);
  equal
    (list (pair string value))
    (leaves s (Lora.make (module Model) ~key ~ranks f32 base))
    (leaves s (Lora.init (module Model) ~key ~ranks base))

(* The matrix dtypes that are exact into float32, each paired with it. *)
let into_float32 =
  Gen.of_list
    (List.filter_map
       (fun (Dtype w) ->
         if Nx.Dtype.exact w f32 then Some (Pair (w, f32)) else None)
       dtypes)

let test_make_lies =
  cases ~id:where_name
    "a factor lies as its matrix does along the axis they share, and whole \
     along its rank axis"
    as_made (fun where ->
      let (Set d) = set_of where in
      let w_at, a_at, b_at, _ = lay d where in
      let layer =
        { Linear.w = Nx.place w_at (Nx.zeros f32 [| 4; 6 |]); b = None }
      in
      let key = Nx.Rng.place d.on (Nx.Rng.key 0) in
      let ads =
        Lora.make (module Linear) ~key ~ranks:(fun _ -> Some 2) f32 layer
      in
      let l = require_some ads.w in
      equal ~msg:"a" (placement ()) a_at (Nx.placement l.a);
      equal ~msg:"b" (placement ()) b_at (Nx.placement l.b))

(* place *)

(* Where the factors given to [Lora.place] lie: on the host, whole on the two
   devices, or each cut by them along its rank axis, which [Lora.adapted]
   refuses. *)
type source = From_host | From_devices | Rank_cut

let source_name = function
  | From_host -> "the host"
  | From_devices -> "two devices, whole"
  | Rank_cut -> "two devices, cut along their rank axes"

type factors = Factors : ('e Nx.float32_t, 'e) Lora.t -> factors

(* An adapter of rank 2 of a [4; 6] matrix, with a [-0.] and a NaN. *)
let source_factors source =
  let a = Array.init 12 (fun i -> float_of_int i -. 5.5) in
  let b = Array.init 8 (fun i -> 0.25 *. float_of_int i) in
  a.(0) <- -0.;
  b.(7) <- Float.nan;
  let a = of_floats f32 [| 2; 6 |] a and b = of_floats f32 [| 4; 2 |] b in
  match source with
  | From_host -> Factors { a; b }
  | From_devices ->
      let (Set d) = Lazy.force two in
      Factors { a = Nx.place d.on a; b = Nx.place d.on b }
  | Rank_cut ->
      let (Set d) = Lazy.force two in
      Factors
        { a = Nx.place (d.split ~axis:0) a; b = Nx.place (d.split ~axis:1) b }

let test_place_lies =
  let rows =
    List.concat_map
      (fun where ->
        List.map (fun s -> (where, s)) [ From_host; From_devices; Rank_cut ])
      (Host :: as_made)
  in
  cases
    ~id:(fun (where, source) ->
      Printf.sprintf "a matrix on %s, factors on %s" (where_name where)
        (source_name source))
    "place lays an adapter where make lays one for the matrix, its elements \
     kept, and adapted takes it"
    rows
    (fun (where, source) ->
      let (Set d) = set_of where in
      let w_at, _, _, _ = lay d where in
      let layer =
        { Linear.w = Nx.place w_at (Nx.zeros Nx.bfloat16 [| 4; 6 |]); b = None }
      in
      let key = Nx.Rng.place d.on (Nx.Rng.key 0) in
      let made =
        Lora.make (module Linear) ~key ~ranks:(fun _ -> Some 2) f32 layer
      in
      let made = require_some made.w in
      let (Factors l) = source_factors source in
      let placed = Lora.place ~matrix:layer.w l in
      equal ~msg:"where a lies" (placement ()) (Nx.placement made.a)
        (Nx.placement placed.a);
      equal ~msg:"where b lies" (placement ()) (Nx.placement made.b)
        (Nx.placement placed.b);
      equal ~msg:"a" value (value_of l.a) (value_of placed.a);
      equal ~msg:"b" value (value_of l.b) (value_of placed.b);
      ignore (adapted_layer ~scale:(Lora.Alpha 1.) layer placed))

(* Agreement with the merged matrix

   At float64 the accumulator is the dtype, so only nx's stated bounds apply.
   With [u] the unit roundoff and [β] the roundings a product of a contraction
   of [K] products passes ([Nx_kernel]'s error bounds), a contraction is within
   [u |r| + (1 + u) γ(β(K)) Σ|a||b|] of its exact result [r] ([Nx.contract]),
   and a product or a sum of two floats within [u] of its own.

   Write [P] for [|bias| + Σ|x||w|] and [T] for [|s| Σ|x||a||b|] at one output.
   To first order in [u]: - the adapted read errs by at most [u ((β(n) + 2) P +
   (β(n) + β(r) + 2) T)]: the matrix's product, the first product and its
   multiplier, the second product, and the sum of the two; - the merged read by
   at most [u ((β(n) + 2) P + (β(n) + β(r) + 3) T)]: the multiplier, the merge's
   contraction onto [w], and the product. The tolerance is twice their sum,
   which covers the terms of second order. A row of a table errs likewise,
   without the product by [x]. *)

let beta k = (((5 * min k 256) + 3) / 4) + ((k + 127) / 128)
let u = epsilon_float /. 2.

type agreement = {
  rank : int;
  outputs : int;
  inputs : int;
  rows : int;
  scale : Lora.scale;
  ids : int array;
  w : float array;
  bias : float array option;
  a : float array;
  b : float array;
  x : float array;
}

let pp_agreement ppf c =
  Format.fprintf ppf
    "@[<v>rank %d, outputs %d, inputs %d, rows %d, %a@,\
     ids [%a]@,\
     w [%a]@,\
     bias %a@,\
     a [%a]@,\
     b [%a]@,\
     x [%a]@]"
    c.rank c.outputs c.inputs c.rows pp_scale c.scale pp_ints c.ids pp_floats
    c.w
    (Format.pp_print_option
       ~none:(fun ppf () -> Format.pp_print_string ppf "None")
       (fun ppf b -> Format.fprintf ppf "[%a]" pp_floats b))
    c.bias pp_floats c.a pp_floats c.b pp_floats c.x

let agreement =
  let open Gen in
  with_pp pp_agreement
  @@ let* rank = int_range 1 4
     and+ outputs = int_range 1 4
     and+ inputs = int_range 1 6
     and+ rows = int_range 1 3
     and+ scale = scale
     and+ bias = bool in
     (* Multiples of 1/32 in [-2; 2]: no product of four underflows. *)
     let term = map (fun k -> float_of_int k /. 32.) (int_range (-64) 64) in
     let terms n = array ~size:(constant n) term in
     let+ ids = array ~size:(int_range 1 4) (int_range 0 (outputs - 1))
     and+ w = terms (outputs * inputs)
     and+ bias = if bias then map Option.some (terms outputs) else constant None
     and+ a = terms (rank * inputs)
     and+ b = terms (outputs * rank)
     and+ x = terms (rows * inputs) in
     { rank; outputs; inputs; rows; scale; ids; w; bias; a; b; x }

(* The largest difference of [y] and [z] over the tolerance [bound] gives each
   element. *)
let worst bound y z =
  let ratio = ref 0. in
  Array.iteri
    (fun k v ->
      let d = Float.abs (v -. z.(k)) in
      if d > 0. then ratio := Float.max !ratio (d /. bound k))
    y;
  !ratio

let law_agrees c =
  let m = c.outputs and n = c.inputs and r = c.rank in
  let w = Nx.create f64 [| m; n |] c.w in
  let p0 = { Linear.w; b = Option.map (Nx.create f64 [| m |]) c.bias } in
  let l =
    { Lora.a = Nx.create f64 [| r; n |] c.a; b = Nx.create f64 [| m; r |] c.b }
  in
  let x = Nx.create f64 [| c.rows; n |] c.x in
  let p = adapted_layer ~scale:c.scale p0 l in
  let merged = Lora.merged (module Linear) p in
  let s = Float.abs (multiplier c.scale r) in
  (* [Σ_q |b.(o, q)| |a.(q, j)|], the magnitude of the update at [(o, j)]. *)
  let update o j =
    let t = ref 0. in
    for q = 0 to r - 1 do
      t := !t +. (Float.abs c.b.((o * r) + q) *. Float.abs c.a.((q * n) + j))
    done;
    s *. !t
  in
  let bn = float_of_int (beta n) and br = float_of_int (beta r) in
  let read k =
    let i = k / m and o = k mod m in
    let bias = match c.bias with Some b -> Float.abs b.(o) | None -> 0. in
    let p = ref bias and t = ref 0. in
    for j = 0 to n - 1 do
      let x = Float.abs c.x.((i * n) + j) in
      p := !p +. (x *. Float.abs c.w.((o * n) + j));
      t := !t +. (x *. update o j)
    done;
    2. *. u *. ((((2. *. bn) +. 4.) *. !p) +. (((2. *. (bn +. br)) +. 5.) *. !t))
  in
  let y = floats (Linear.apply p x) in
  let z = floats (Linear.apply merged x) in
  cover "a read that differs from the merged matrix's" (y <> z);
  at_most ~msg:"Linear.apply, over its tolerance" float_exact ~than:1.
    (worst read y z);
  let ids =
    Nx.create Nx.int64 [| Array.length c.ids |] (Array.map Int64.of_int c.ids)
  in
  let row k =
    let o = c.ids.(k / n) and j = k mod n in
    2. *. u
    *. ((2. *. Float.abs c.w.((o * n) + j))
       +. (((2. *. br) +. 4.) *. update o j))
  in
  at_most ~msg:"Embedding.apply, over its tolerance" float_exact ~than:1.
    (worst row
       (floats (Embedding.apply (adapted_table ~scale:c.scale w l) ids))
       (floats (Embedding.apply { table = merged.w } ids)))

(* Gradients on devices

   With [c] constant, the gradient of [Σ c ⊙ Linear.apply p x] is [s Σ_i Σ_o
   c.(i, o) b.(o, q) x.(i, j)] at [a.(q, j)] and [s Σ_i Σ_j c.(i, o) x.(i, j)
   a.(q, j)] at [b.(o, q)]: a sum, over the rows and over one axis of the
   matrix, of products of four numbers. In whatever order a side sums them, a
   term passes at most [β] roundings for each axis summed, which holds for a sum
   that devices cut in two and join, and one for each of its three products. So
   each side errs by at most [u (β(rows) + β(k) + 3)] times the sum of the
   terms' magnitudes, [k] the extent of the matrix's axis summed, and that sum
   is the same gradient at the magnitudes of [a], [b], [x], [c] and [s]. The
   tolerance is twice the two sides' sum. *)

let magnitude = function
  | Lora.Alpha alpha -> Lora.Alpha (Float.abs alpha)
  | Lora.Rs_alpha alpha -> Lora.Rs_alpha (Float.abs alpha)

(* The gradient at the adapter's factors of [Σ c ⊙ Linear.apply ~sum p x], the
   layer lying as [where] says, at the case's numbers or at their magnitudes. *)
let gradient_at where ~x_cut ~sum ~magnitudes (c : agreement) =
  let (Set d) = set_of where in
  let m = c.outputs and n = c.inputs and r = c.rank in
  let of_case at shape xs =
    let xs = if magnitudes then Array.map Float.abs xs else xs in
    Nx.place at (Nx.create f64 shape xs)
  in
  let w_at, a_at, b_at, bias_at = lay d where in
  let p0 =
    {
      Linear.w = of_case w_at [| m; n |] c.w;
      b = Option.map (of_case bias_at [| m |]) c.bias;
    }
  in
  let l =
    { Lora.a = of_case a_at [| r; n |] c.a; b = of_case b_at [| m; r |] c.b }
  in
  let x_at = if x_cut then inputs_cut d where ~axis:1 else d.on in
  let x = of_case x_at [| c.rows; n |] c.x in
  let weights = Nx.Rng.normal ~key:(Nx.Rng.key 7) f64 [| c.rows; m |] in
  let weights = if magnitudes then Nx.abs weights else weights in
  let scale = if magnitudes then magnitude c.scale else c.scale in
  let objective l =
    let y = closed (Linear.apply ~sum (adapted_layer ~scale p0 l) x) in
    Nx.sum (Nx.mul y (Nx.place (Nx.placement y) weights))
  in
  let lora : _ T.t = T.instantiate (module Lora) in
  let g = Rune.grad lora objective l in
  (floats (closed g.a), floats (closed g.b))

let on_two =
  let pp ppf where = Format.pp_print_string ppf (where_name where) in
  Gen.(quad agreement (of_list ~pp on_devices) bool bool)

let law_gradient ((c : agreement), where, cut, sum) =
  let x_cut = cut && where <> Outputs in
  let a, b = gradient_at where ~x_cut ~sum ~magnitudes:false c in
  let a0, b0 = gradient_at Host ~x_cut ~sum ~magnitudes:false c in
  let sa, sb = gradient_at Host ~x_cut ~sum ~magnitudes:true c in
  let bound k sums i =
    4. *. u *. float_of_int (beta c.rows + beta k + 3) *. sums.(i)
  in
  List.iter (fun v -> cover ("on " ^ where_name v) (v = where)) on_devices;
  cover "x is cut along its inputs" x_cut;
  cover "~sum:true" sum;
  cover "a bias" (c.bias <> None);
  at_most ~msg:"a's gradient, over its tolerance" float_exact ~than:1.
    (worst (bound c.outputs sa) a a0);
  at_most ~msg:"b's gradient, over its tolerance" float_exact ~than:1.
    (worst (bound c.inputs sb) b b0)

(* Transformations, at float64 on the host *)

let normal k shape = Nx.Rng.normal ~key:(Nx.Rng.key k) f64 shape
let scale8 = Lora.Alpha 8.

let base () =
  {
    Model.tok = { Embedding.table = normal 1 [| 5; 3 |] };
    l1 = { Linear.w = normal 2 [| 4; 3 |]; b = Some (normal 3 [| 4 |]) };
    l2 = { Linear.w = normal 4 [| 3; 4 |]; b = None };
  }

let factors k w r =
  {
    Lora.a = Nx.mul_s (normal k [| r; Nx.dim 1 w |]) 0.3;
    b = Nx.mul_s (normal (k + 1) [| Nx.dim 0 w; r |]) 0.3;
  }

let adapters (base : _ Model.t) =
  adapters_of
    (factors 10 base.tok.table 2, factors 12 base.l1.w 1, factors 14 base.l2.w 2)

let model_adapters :
    ( ((Nx.host Nx.float64_t, Nx.host) Lora.t option, Nx.host) Model.t,
      Nx.host )
    T.t =
  T.instantiate (module Model_adapters)

let lora64 : ((Nx.host Nx.float64_t, Nx.host) Lora.t, Nx.host) T.t =
  T.instantiate (module Lora)

let ids = Nx.create Nx.int64 [| 2; 3 |] [| 0L; 1L; 2L; 4L; 4L; 3L |]
let loss y = Nx.sum (Nx.square y)
let grads_ok = function Ok () -> () | Error m -> fail m

(* Values a compiled call or a transformation may reassociate. *)
let near = float_rel ~rel:1e-11 ~abs:1e-13
let near_value = pair (array int) (array near)

let test_gradients () =
  let base = base () in
  let objective a =
    loss (Model.apply (Lora.adapted (module Model) ~scale:scale8 base a) ids)
  in
  grads_ok
    (Rune.check_grads ~eps:1e-5 ~tol:1e-6 model_adapters objective
       (adapters base))

let test_jit () =
  Compiled.here ();
  let base = base () in
  let ads = adapters base in
  let forward a ids =
    Model.apply (Lora.adapted (module Model) ~scale:scale8 base a) ids
  in
  let objective a = loss (forward a ids) in
  equal ~msg:"the adapters an argument" near_value
    (value_of (forward ads ids))
    (value_of
       (Rune.jit
          T.(model_adapters @-> tensor @-> returns tensor)
          forward ads ids));
  let p = Lora.adapted (module Model) ~scale:scale8 base ads in
  equal ~msg:"the adapted model captured" near_value
    (value_of (Model.apply p ids))
    (value_of
       (Rune.jit
          T.(tensor @-> returns tensor)
          (fun ids -> Model.apply p ids)
          ids));
  equal ~msg:"Rune.grad compiled"
    (list (pair string near_value))
    (leaves model_adapters (Rune.grad model_adapters objective ads))
    (leaves model_adapters
       (Rune.jit
          T.(model_adapters @-> returns model_adapters)
          (fun a -> Rune.grad model_adapters objective a)
          ads));
  let compiled a =
    loss
      (Rune.jit T.(model_adapters @-> tensor @-> returns tensor) forward a ids)
  in
  equal ~msg:"Rune.grad of a compiled forward, the adapters its argument"
    (list (pair string near_value))
    (leaves model_adapters (Rune.grad model_adapters objective ads))
    (leaves model_adapters (Rune.grad model_adapters compiled ads))

(* A square layer, an adapter of it and an input. *)
let square_layer () =
  let layer =
    { Linear.w = normal 20 [| 3; 3 |]; b = Some (normal 21 [| 3 |]) }
  in
  (layer, factors 22 layer.w 2, normal 24 [| 2; 3 |])

(* A compiled read that takes its dropout key as an argument drops as the eager
   read does under each key, and the three keys give three reads. *)
let test_jit_dropout () =
  Compiled.here ();
  let layer, l, x = square_layer () in
  let read l key x =
    let p = adapted_layer ~scale:scale8 ~dropout:(0.5, key) layer l in
    Linear.apply p x
  in
  let compiled =
    Rune.jit T.(lora64 @-> Nx.Rng.ptree @-> tensor @-> returns tensor) read
  in
  let eager =
    List.map
      (fun k ->
        let key = Nx.Rng.key k in
        let y = value_of (read l key x) in
        equal
          ~msg:(Printf.sprintf "key %d" k)
          near_value y
          (value_of (compiled l key x));
        y)
      [ 1; 2; 3 ]
  in
  equal ~msg:"reads that differ" int 3
    (List.length (List.sort_uniq compare eager))

(* Handles: the read of a handle of [x] is the read of [x], and ends the
   handle. *)
let test_handles () =
  let layer, l, x = square_layer () in
  let p = adapted_layer ~scale:scale8 layer l in
  let ends name p =
    let h = Nx.donate (Nx.copy x) in
    equal ~msg:name value
      (value_of (Linear.apply p x))
      (value_of (Linear.apply p h));
    is_some ~msg:(name ^ ", the handle has ended") (Nx.Prim.dead h)
  in
  ends "Linear.apply" p;
  ends "Linear.apply, with dropout"
    (adapted_layer ~scale:scale8 ~dropout:(0.5, Nx.Rng.key 9) layer l);
  ends "Linear.apply, a matrix adapted twice"
    (adapted_layer ~scale:scale8 p (factors 27 layer.w 1));
  let table = normal 28 [| 5; 3 |] in
  let tok = adapted_table ~scale:scale8 table (factors 29 table 2) in
  let h = Nx.donate (Nx.copy ids) in
  equal ~msg:"Embedding.apply" value
    (value_of (Embedding.apply tok ids))
    (value_of (Embedding.apply tok h));
  is_some ~msg:"Embedding.apply, the handle has ended" (Nx.Prim.dead h);
  (* A handle of a value a transformation traces is read as the value. *)
  let twice ~donate l =
    let p = adapted_layer ~scale:scale8 layer l in
    let h = Nx.tanh (Linear.apply p x) in
    Linear.apply p (if donate then Nx.donate h else h)
  in
  let gradient ~donate =
    leaves lora64 (Rune.grad lora64 (fun l -> loss (twice ~donate l)) l)
  in
  equal ~msg:"under Rune.grad"
    (list (pair string near_value))
    (gradient ~donate:false) (gradient ~donate:true);
  Compiled.here ();
  equal ~msg:"under Rune.jit" near_value
    (value_of (twice ~donate:false l))
    (value_of (Rune.jit T.(lora64 @-> returns tensor) (twice ~donate:true) l))

(* On two devices, the matrix, factor [a] and the input cut along the inputs. *)
let test_handle_cut () =
  let (Set d) = Lazy.force two in
  let cut = d.split ~axis:1 in
  let layer = { Linear.w = Nx.place cut (normal 30 [| 3; 4 |]); b = None } in
  let l =
    {
      Lora.a = Nx.place cut (normal 31 [| 2; 4 |]);
      b = Nx.place d.on (normal 32 [| 3; 2 |]);
    }
  in
  let p = adapted_layer ~scale:scale8 layer l in
  let x = Nx.place cut (normal 33 [| 2; 4 |]) in
  let h = Nx.donate (Nx.copy x) in
  equal (placed ())
    (at_value (Linear.apply ~sum:true p x))
    (at_value (Linear.apply ~sum:true p h));
  is_some ~msg:"the handle has ended" (Nx.Prim.dead h)

type construct = Remat | Scan | Iterate | Switch

let construct_name = function
  | Remat -> "Rune.remat"
  | Scan -> "Rune.scan"
  | Iterate -> "Rune.iterate"
  | Switch -> "Rune.switch"

let step p c = Nx.tanh (Linear.apply p c)
let row k = normal (30 + k) [| 2; 3 |]

(* A function of [x] whose staged part captures the layer [p]. *)
let staged construct p x =
  match construct with
  | Remat -> Rune.remat T.(tensor @-> returns tensor) (step p) x
  | Scan ->
      let step c row =
        let c = step p (Nx.add c row) in
        (c, c)
      in
      fst
        (Rune.scan T.tensor T.tensor T.tensor step ~init:x
           (Nx.stack [ row 0; row 1 ]))
  | Iterate ->
      fst
        (Rune.iterate
           T.(pair tensor tensor)
           ~max:4
           ~until:(fun (_, k) -> Nx.greater_equal_s k 2.)
           (fun (c, k) -> (step p c, Nx.add_s k 1.))
           (x, Nx.scalar f64 0.))
  | Switch ->
      Rune.switch T.tensor (Nx.scalar Nx.int32 1l)
        [ (fun () -> Nx.neg x); (fun () -> step p x) ]

(* What [staged] computes, written without its construct. *)
let unstaged construct p x =
  match construct with
  | Remat | Switch -> step p x
  | Scan -> step p (Nx.add (step p (Nx.add x (row 0))) (row 1))
  | Iterate -> step p (step p x)

let test_constructs =
  cases ~id:construct_name
    "a staged function that captures an adapted layer computes the layer's \
     read, and under Rune.grad and Rune.jit of it the adapter's gradient"
    [ Remat; Scan; Iterate; Switch ] (fun construct ->
      let layer, l, x = square_layer () in
      let adapted l = adapted_layer ~scale:scale8 layer l in
      let objective f l = loss (f construct (adapted l) x) in
      let expected = leaves lora64 (Rune.grad lora64 (objective unstaged) l) in
      equal ~msg:"eagerly" near_value
        (value_of (unstaged construct (adapted l) x))
        (value_of (staged construct (adapted l) x));
      equal ~msg:"under Rune.grad"
        (list (pair string near_value))
        expected
        (leaves lora64 (Rune.grad lora64 (objective staged) l));
      Compiled.here ();
      equal ~msg:"under Rune.jit of Rune.grad"
        (list (pair string near_value))
        expected
        (leaves lora64
           (Rune.jit
              T.(lora64 @-> returns lora64)
              (fun l -> Rune.grad lora64 (objective staged) l)
              l)))

let test_vmap () =
  let layer, l1, x = square_layer () in
  let l2 = factors 26 layer.w 2 in
  let read l = Linear.apply (adapted_layer ~scale:scale8 layer l) x in
  let stacked =
    { Lora.a = Nx.stack [ l1.a; l2.a ]; b = Nx.stack [ l1.b; l2.b ] }
  in
  equal near_value
    (value_of (Nx.stack [ read l1; read l2 ]))
    (value_of (Rune.vmap T.(lora64 @-> returns tensor) read stacked))

let test_made_outside () =
  let base = base () in
  let ads = adapters base in
  let p = Lora.adapted (module Model) ~scale:scale8 base ads in
  let g = Rune.grad model_adapters (fun _ -> loss (Model.apply p ids)) ads in
  equal
    (list (pair string value))
    (leaves model_adapters
       (T.map model_adapters (fun _ x -> Nx.zeros_like x) ads))
    (leaves model_adapters g)

(* Refusals *)

(* What nx raises with on an adapted matrix, after the function's name. *)
let sentence what =
  what
  ^ " is a matrix adapted by Kaun.Lora.adapted, which only Kaun.Linear.apply \
     and Kaun.Embedding.apply read; compute it with Kaun.Lora.merged, or give \
     a transformation the adapters and call Kaun.Lora.adapted in its function"

(* A call by name, and the message it raises [Invalid_argument] with. *)
type refusal = Refusal : string * string * (unit -> 'a) -> refusal

let refuses name message call = Refusal (name, message, call)

let refusals title rows =
  cases
    ~id:(fun (Refusal (name, _, _)) -> name)
    title rows
    (fun (Refusal (_, message, call)) -> raises (Invalid_argument message) call)

let extents = (5, 3, 4)
let zeros_lora dt a b = { Lora.a = Nx.zeros dt a; b = Nx.zeros dt b }

let no_adapters =
  {
    Model.tok = { Embedding.table = None };
    l1 = { Linear.w = None; b = Some None };
    l2 = { Linear.w = None; b = None };
  }

(* The model's adapters with [l] at [l1.w], a matrix of shape [4; 3]. *)
let at_l1 l = { no_adapters with l1 = { Linear.w = Some l; b = Some None } }
let l1_rank r = ranks_of [| None; Some r; None |]

let bias_rank path =
  match T.Path.segments path with
  | [ Field "l1"; Field "b" ] -> Some 2
  | _ -> None

let key0 = Nx.Rng.key 0
let alpha1 = Lora.Alpha 1.

let test_make_refuses =
  let make ranks dt base () =
    Lora.make (module Model) ~key:key0 ~ranks dt (blank base extents)
  in
  let init ranks base () =
    Lora.init (module Model) ~key:key0 ~ranks (blank base extents)
  in
  refusals "make and init raise, naming the parameter"
    [
      refuses "a rank at a bias"
        "Lora.make: l1.b: a rank at a parameter of shape [4], which is no \
         matrix"
        (make bias_rank f32 f32);
      refuses "rank 0" "Lora.make: l1.w: rank 0 is not positive"
        (make (l1_rank 0) f32 f32);
      refuses "a negative rank" "Lora.make: l1.w: rank -1 is not positive"
        (make (l1_rank (-1)) f32 f32);
      refuses "a float64 matrix, float32 adapters"
        "Lora.make: l1.w: float64 is not exact into the adapter's float32"
        (make (l1_rank 2) f32 f64);
      refuses "a float32 matrix, bfloat16 adapters"
        "Lora.make: l1.w: float32 is not exact into the adapter's bfloat16"
        (make (l1_rank 2) Nx.bfloat16 f32);
      refuses "init, a rank at a bias"
        "Lora.init: l1.b: a rank at a parameter of shape [4], which is no \
         matrix"
        (init bias_rank f32);
      refuses "init, rank 0" "Lora.init: l1.w: rank 0 is not positive"
        (init (l1_rank 0) f32);
      refuses "init, a float64 matrix"
        "Lora.init: l1.w: float64 is not exact into the adapter's float32"
        (init (l1_rank 2) f64);
    ]

(* A layer of a [3; 4] matrix on the two devices and an adapter of it whose
   factor [a], or [b], the devices cut along its rank axis. *)
type one = Adapt | Merge | Apply

let rank_cut ~a one () =
  let (Set d) = Lazy.force two in
  let at cut = if cut then d.split else fun ~axis:_ -> d.on in
  let layer =
    { Linear.w = Nx.place d.on (Nx.zeros f32 [| 3; 4 |]); b = None }
  in
  let l =
    {
      Lora.a = Nx.place (at a ~axis:0) (Nx.zeros f32 [| 2; 4 |]);
      b = Nx.place (at (not a) ~axis:1) (Nx.zeros f32 [| 3; 2 |]);
    }
  in
  let x = Nx.place d.on (Nx.zeros f32 [| 4 |]) in
  match one with
  | Adapt -> ignore (adapted_layer ~scale:alpha1 layer l)
  | Merge -> ignore (Lora.merge ~scale:alpha1 l layer.w)
  | Apply -> ignore (Lora.apply ~scale:alpha1 l x)

let test_adapted_refuses =
  let adapted ?(scale = alpha1) ?dropout base ads () =
    Lora.adapted (module Model) ~scale ?dropout (blank base extents) ads
  in
  let fits = at_l1 (zeros_lora f32 [| 2; 3 |] [| 4; 2 |]) in
  let factors a b = adapted f32 (at_l1 (zeros_lora f32 a b)) in
  refusals "adapted raises, naming the parameter where there is one"
    [
      refuses "an adapter at a bias"
        "Lora.adapted: l1.b: an adapter of a value of shape [4], which is no \
         matrix"
        (adapted f32
           {
             no_adapters with
             l1 =
               {
                 Linear.w = None;
                 b = Some (Some (zeros_lora f32 [| 2; 3 |] [| 4; 2 |]));
               };
           });
      refuses "factors of another matrix"
        "Lora.adapted: l1.w: factors a [2; 5] and b [4; 2] are not [r; 3] and \
         [4; r], as the matrix [4; 3] takes"
        (factors [| 2; 5 |] [| 4; 2 |]);
      refuses "factors of two ranks"
        "Lora.adapted: l1.w: factors a [2; 3] and b [4; 3] are not [r; n] and \
         [m; r], r >= 1"
        (factors [| 2; 3 |] [| 4; 3 |]);
      refuses "factors of rank 0"
        "Lora.adapted: l1.w: factors a [0; 3] and b [4; 0] are not [r; n] and \
         [m; r], r >= 1"
        (factors [| 0; 3 |] [| 4; 0 |]);
      refuses "a factor that is no matrix"
        "Lora.adapted: l1.w: factors a [3] and b [4; 1] are not [r; n] and [m; \
         r], r >= 1"
        (factors [| 3 |] [| 4; 1 |]);
      refuses "a float64 matrix, a float32 adapter"
        "Lora.adapted: l1.w: float64 is not exact into the adapter's float32"
        (adapted f64 fits);
      refuses "factor a cut along its rank axis"
        "Lora.adapted: w: factor a is cut along its rank axis"
        (rank_cut ~a:true Adapt);
      refuses "factor b cut along its rank axis"
        "Lora.adapted: w: factor b is cut along its rank axis"
        (rank_cut ~a:false Adapt);
      refuses "a dropout rate of 1"
        "Lora.adapted: dropout rate 1 is outside [0, 1)"
        (adapted ~dropout:(1., key0) f32 fits);
      refuses "a negative dropout rate"
        "Lora.adapted: dropout rate -0.5 is outside [0, 1)"
        (adapted ~dropout:(-0.5, key0) f32 fits);
      refuses "a NaN dropout rate"
        "Lora.adapted: dropout rate nan is outside [0, 1)"
        (adapted ~dropout:(Float.nan, key0) f32 fits);
      refuses "a batch of dropout keys"
        "Lora.adapted: the dropout key is a batch of keys of shape [2]"
        (adapted ~dropout:(0.5, Nx.Rng.split_batch ~n:2 key0) f32 fits);
      refuses "Alpha nan" "Lora.adapted: scale nan is not finite"
        (adapted ~scale:(Alpha Float.nan) f32 fits);
      refuses "Rs_alpha infinity" "Lora.adapted: scale inf is not finite"
        (adapted ~scale:(Rs_alpha Float.infinity) f32 fits);
      refuses "a multiplier past the adapter's float32"
        "Lora.adapted: l1.w: multiplier 5e+38 is not finite in the adapter's \
         float32"
        (adapted ~scale:(Alpha 1e39) f32 fits);
      refuses "a multiplier past the adapter's float16"
        "Lora.adapted: l1.w: multiplier 500000 is not finite in the adapter's \
         float16"
        (adapted ~scale:(Alpha 1e6) Nx.float16
           (at_l1 (zeros_lora Nx.float16 [| 2; 3 |] [| 4; 2 |])));
      refuses "a multiplier past the adapter's bfloat16"
        "Lora.adapted: l1.w: multiplier 5e+38 is not finite in the adapter's \
         bfloat16"
        (adapted ~scale:(Alpha 1e39) Nx.bfloat16
           (at_l1 (zeros_lora Nx.bfloat16 [| 2; 3 |] [| 4; 2 |])));
    ]

let test_one_refuses =
  let merge ?(scale = alpha1) l w () = Lora.merge ~scale l w in
  let apply ?(scale = alpha1) l x () = Lora.apply ~scale l x in
  let fits = zeros_lora f32 [| 2; 4 |] [| 3; 2 |] in
  let w = Nx.zeros f32 [| 3; 4 |] in
  let x = Nx.zeros f32 [| 4 |] in
  refusals "merge and apply raise, without a path"
    [
      refuses "merge, factors of another matrix"
        "Lora.merge: factors a [2; 5] and b [3; 2] are not [r; 4] and [3; r], \
         as the matrix [3; 4] takes"
        (merge (zeros_lora f32 [| 2; 5 |] [| 3; 2 |]) w);
      refuses "merge, factors of two ranks"
        "Lora.merge: factors a [2; 4] and b [3; 3] are not [r; n] and [m; r], \
         r >= 1"
        (merge (zeros_lora f32 [| 2; 4 |] [| 3; 3 |]) w);
      refuses "merge, a float64 matrix"
        "Lora.merge: float64 is not exact into the adapter's float32"
        (merge fits (Nx.zeros f64 [| 3; 4 |]));
      refuses "merge, a value that is no matrix"
        "Lora.merge: an adapter of a value of shape [3; 4; 1], which is no \
         matrix"
        (merge fits (Nx.zeros f32 [| 3; 4; 1 |]));
      refuses "merge, factor a cut along its rank axis"
        "Lora.merge: factor a is cut along its rank axis"
        (rank_cut ~a:true Merge);
      refuses "merge, Alpha nan" "Lora.merge: scale nan is not finite"
        (merge ~scale:(Alpha Float.nan) fits w);
      refuses "merge, a multiplier past the adapter's float32"
        "Lora.merge: multiplier 5e+38 is not finite in the adapter's float32"
        (merge ~scale:(Alpha 1e39) fits w);
      refuses "apply, a multiplier past the adapter's float32"
        "Lora.apply: multiplier -7.07107e+38 is not finite in the adapter's \
         float32"
        (apply ~scale:(Rs_alpha (-1e39)) fits x);
      refuses "apply, factors of two ranks"
        "Lora.apply: factors a [2; 4] and b [3; 5] are not [r; n] and [m; r], \
         r >= 1"
        (apply (zeros_lora f32 [| 2; 4 |] [| 3; 5 |]) x);
      refuses "apply, factor b cut along its rank axis"
        "Lora.apply: factor b is cut along its rank axis"
        (rank_cut ~a:false Apply);
      refuses "apply, a 0-d x" "Lora.apply: x is 0-d, without an axis of inputs"
        (apply fits (Nx.scalar f32 1.));
      refuses "apply, a float64 x"
        "Lora.apply: float64 is not exact into the adapter's float32"
        (apply fits (Nx.zeros f64 [| 4 |]));
      refuses "apply, Rs_alpha -infinity" "Lora.apply: scale -inf is not finite"
        (apply ~scale:(Rs_alpha Float.neg_infinity) fits x);
    ]

let test_place_refuses =
  let place l w () = Lora.place ~matrix:w l in
  let fits = zeros_lora f32 [| 2; 4 |] [| 3; 2 |] in
  let w = Nx.zeros f32 [| 3; 4 |] in
  refusals "place raises, without a path"
    [
      refuses "a value that is no matrix"
        "Lora.place: an adapter of a value of shape [3; 4; 1], which is no \
         matrix"
        (place fits (Nx.zeros f32 [| 3; 4; 1 |]));
      refuses "factors of another matrix"
        "Lora.place: factors a [2; 5] and b [3; 2] are not [r; 4] and [3; r], \
         as the matrix [3; 4] takes"
        (place (zeros_lora f32 [| 2; 5 |] [| 3; 2 |]) w);
      refuses "factors of two ranks"
        "Lora.place: factors a [2; 4] and b [3; 3] are not [r; n] and [m; r], \
         r >= 1"
        (place (zeros_lora f32 [| 2; 4 |] [| 3; 3 |]) w);
      refuses "factors of rank 0"
        "Lora.place: factors a [0; 4] and b [3; 0] are not [r; n] and [m; r], \
         r >= 1"
        (place (zeros_lora f32 [| 0; 4 |] [| 3; 0 |]) w);
      refuses "a float64 matrix, a float32 adapter"
        "Lora.place: float64 is not exact into the adapter's float32"
        (place fits (Nx.zeros f64 [| 3; 4 |]));
    ]

let model : ((Nx.host Nx.float64_t, Nx.host) Model.t, Nx.host) T.t =
  T.instantiate (module Model)

let linear : ((Nx.host Nx.float64_t, Nx.host) Linear.t, Nx.host) T.t =
  T.instantiate (module Linear)

let matrix : (Nx.host Nx.float64_t, Nx.host) T.t = T.instantiate (module Matrix)

(* A fresh model with every matrix adapted, and its adapters. *)
let adapted_model () =
  let base = base () in
  let ads = adapters base in
  (Lora.adapted (module Model) ~scale:scale8 base ads, ads)

(* A fresh model adapted at [l1.w] alone: a function over a model meets its
   matrices in an order of its own. *)
let adapted_at_l1 () =
  let base = base () in
  Lora.adapted
    (module Model)
    ~scale:scale8 base
    (at_l1 (factors 12 base.l1.w 1))

let test_donated_refuses =
  let spent x =
    let handle = Nx.donate (Nx.copy x) in
    ignore (Nx.neg handle);
    handle
  in
  refusals
    "a donated adapted matrix raises, naming its path, and a spent handle \
     given to an adapted layer under the layer's name"
    [
      refuses "Linear.apply, a spent handle as x"
        "Linear.apply: float64 [2; 3] was donated to Nx.neg" (fun () ->
          let layer, l, x = square_layer () in
          Linear.apply (adapted_layer ~scale:scale8 layer l) (spent x));
      refuses "Embedding.apply, a spent handle as ids"
        "Embedding.apply: int64 [2; 3] was donated to Nx.neg" (fun () ->
          let p, _ = adapted_model () in
          Embedding.apply p.tok (spent ids));
      refuses "Linear.apply" "Linear.apply: the adapted matrix l1.w was donated"
        (fun () ->
          let p, _ = adapted_model () in
          ignore (T.donate model p);
          Linear.apply p.l1 (normal 40 [| 3 |]));
      refuses "Embedding.apply"
        "Embedding.apply: the adapted matrix tok.table was donated" (fun () ->
          let p, _ = adapted_model () in
          ignore (T.donate model p);
          Embedding.apply p.tok ids);
      refuses "Lora.merged"
        "Lora.merged: the adapted matrix tok.table was donated" (fun () ->
          let p, _ = adapted_model () in
          ignore (T.donate model p);
          Lora.merged (module Model) p);
      refuses "Lora.merged, a matrix at the root"
        "Lora.merged: the adapted matrix at the root was donated" (fun () ->
          let w = normal 41 [| 3; 4 |] in
          let p =
            Lora.adapted (module Matrix) ~scale:scale8 w (Some (factors 42 w 2))
          in
          ignore (T.donate matrix p);
          Lora.merged (module Matrix) p);
    ]

let test_nx_refuses =
  let on name by call =
    refuses name
      (by ^ ": " ^ sentence "l1.w")
      (fun () ->
        let p, _ = adapted_model () in
        call p.Model.l1.Linear.w)
  in
  let over name by call =
    refuses name
      (by ^ ": " ^ sentence "l1.w")
      (fun () -> call (adapted_at_l1 ()))
  in
  refusals
    "an operation of nx on an adapted matrix, or a read of its elements, \
     raises with the function, the path and what to do"
    [
      on "Nx.transpose" "Nx.transpose" Nx.transpose;
      on "Nx.neg" "Nx.neg" Nx.neg;
      on "Nx.add" "Nx.add" (fun w -> Nx.add w w);
      on "Nx.add, the second operand" "Nx.add" (fun w ->
          Nx.add (normal 43 [| 4; 3 |]) w);
      on "Nx.mul_s" "Nx.mul_s" (fun w -> Nx.mul_s w 2.);
      on "Nx.sum" "Nx.sum" (fun w -> Nx.sum w);
      on "Nx.matmul" "Nx.matmul" (fun w -> Nx.matmul w (normal 44 [| 3 |]));
      on "Nx.take" "Nx.take" (fun w ->
          Nx.take ~axis:0 (Nx.create Nx.int64 [| 1 |] [| 0L |]) w);
      on "Nx.reshape" "Nx.reshape" (Nx.reshape [| 3; 4 |]);
      on "Nx.copy" "Nx.copy" Nx.copy;
      on "Nx.place" "Nx.place" (Nx.place Nx.Host.on);
      on "Nx.cast to another dtype" "Nx.cast" (Nx.cast f32);
      on "Nx.to_array" "Nx.to_array" Nx.to_array;
      on "Nx.item" "Nx.item" (Nx.item [ 0; 0 ]);
      over "Nx.Ptree.place" "Nx.Ptree.place" (T.place (module Model) Nx.Host.on);
      over "Nx.Ptree.cast" "Nx.Ptree.cast" (T.cast (module Model) f32);
      over "Nx.Ptree.norm" "Nx.Ptree.norm" (T.norm model f64);
      refuses "a matrix at the root"
        ("Nx.transpose: " ^ sentence "the value")
        (fun () ->
          let w = normal 41 [| 3; 4 |] in
          Nx.transpose
            (Lora.adapted
               (module Matrix)
               ~scale:scale8 w
               (Some (factors 42 w 2))));
    ]

(* Each entry point of rune that takes arguments, given an adapted layer or its
   adapted matrix among them. [Rune.switch], [Rune.cond] and [Rune.cond'] take
   an index or a predicate, which no float matrix is. *)
let test_rune_refuses =
  let given ?(at = "") by call =
    refuses (by ^ at)
      (by ^ ": " ^ sentence "w")
      (fun () ->
        Compiled.here ();
        let layer, l, x = square_layer () in
        call (adapted_layer ~scale:scale8 layer l) layer x)
  in
  let app x (p : _ Linear.t) = Linear.apply p x in
  let objective x p = loss (app x p) in
  let of_linear = T.(linear @-> returns tensor) in
  let far t = Nx.greater_s (Nx.sum t) 100. in
  let twice x = Nx.stack [ x; x ] in
  refusals
    "an entry point of rune given an adapted matrix among its arguments raises \
     at the call, under its name"
    [
      given "Rune.jvp" ~at:", parameters" (fun p layer x ->
          Rune.jvp linear T.tensor (app x) p layer);
      given "Rune.jvp" ~at:", tangents" (fun p layer x ->
          Rune.jvp linear T.tensor (app x) layer p);
      given "Rune.grad" (fun p _ x -> Rune.grad linear (objective x) p);
      given "Rune.value_and_grad" (fun p _ x ->
          Rune.value_and_grad linear (objective x) p);
      given "Rune.value_and_grad_aux" (fun p _ x ->
          let f p = (objective x p, app x p) in
          Rune.value_and_grad_aux linear T.tensor f p);
      given "Rune.vjp" (fun p _ x -> Rune.vjp linear T.tensor (app x) p);
      given "Rune.linearize" (fun p _ x ->
          Rune.linearize linear T.tensor (app x) p);
      given "Rune.linear_transpose" (fun p _ x ->
          Rune.linear_transpose linear T.tensor (app x) p);
      given "Rune.check_grads" (fun p _ x ->
          Rune.check_grads linear (objective x) p);
      given "Rune.custom_jvp" (fun p _ x ->
          let f p = (app x p, app x) in
          Rune.custom_jvp linear T.tensor f p);
      given "Rune.custom_vjp" (fun p layer x ->
          let f p = (app x p, fun _ -> layer) in
          Rune.custom_vjp linear T.tensor f p);
      given "Rune.custom_transpose" (fun p layer x ->
          let transpose _ = layer in
          Rune.custom_transpose linear T.tensor (app x) ~transpose p);
      given "Rune.check_transpose" (fun p layer x ->
          let transpose _ = layer in
          Rune.check_transpose linear T.tensor (app x) ~transpose p);
      given "Rune.vmap" (fun p _ x -> Rune.vmap of_linear (app x) p);
      given "Rune.scan" ~at:", init" (fun p _ x ->
          let step p row = (p, app row p) in
          Rune.scan linear T.tensor T.tensor step ~init:p (twice x));
      given "Rune.scan" ~at:", xs" (fun p _ x ->
          let step c (row : _ Linear.t) = (c, Nx.add c row.w) in
          Rune.scan T.tensor linear T.tensor step ~init:x p);
      given "Rune.iterate" (fun p _ x ->
          Rune.iterate
            T.(pair linear tensor)
            ~max:2
            ~until:(fun (_, n) -> far n)
            (fun (p, n) -> (p, Nx.add n (app x p)))
            (p, x));
      given "Rune.callback" (fun p _ x ->
          Rune.callback of_linear ~like:x (app x) p);
      given "Rune.remat" (fun p _ x -> Rune.remat of_linear (app x) p);
      given "Rune.jit" (fun p _ x -> Rune.jit of_linear (app x) p);
      given "Rune.program" (fun p _ x -> Rune.program linear T.tensor (app x) p);
      given "Rune.eval_shape" (fun p _ x ->
          Rune.eval_shape linear T.tensor (app x) p);
      given "Rune.footprint" (fun p _ x -> Rune.footprint of_linear (app x) p);
      given "Rune.jvp'" ~at:", argument" (fun p layer _ ->
          Rune.jvp' Nx.neg p.w layer.w);
      given "Rune.jvp'" ~at:", tangent" (fun p layer _ ->
          Rune.jvp' Nx.neg layer.w p.w);
      given "Rune.jacfwd'" (fun p _ _ -> Rune.jacfwd' Nx.neg p.w);
      given "Rune.grad'" (fun p _ _ -> Rune.grad' Nx.sum p.w);
      given "Rune.value_and_grad'" (fun p _ _ ->
          Rune.value_and_grad' Nx.sum p.w);
      given "Rune.vjp'" (fun p _ _ -> Rune.vjp' Nx.neg p.w);
      given "Rune.jacrev'" (fun p _ _ -> Rune.jacrev' Nx.neg p.w);
      given "Rune.scan'" ~at:", init" (fun p _ x ->
          let step c row = (Nx.add c row, c) in
          Rune.scan' step ~init:p.w (twice x));
      given "Rune.scan'" ~at:", xs" (fun p _ x ->
          let step c row = (Nx.add c row, c) in
          Rune.scan' step ~init:x p.w);
      given "Rune.iterate'" (fun p _ _ ->
          Rune.iterate' ~max:2 ~until:far Nx.neg p.w);
      given "Rune.vmap'" (fun p _ _ -> Rune.vmap' Nx.neg p.w);
      given "Rune.jit'" (fun p _ _ -> Rune.jit' Nx.neg p.w);
    ]

(* A compiled function that returns an adapted layer, and one that captures an
   adapted layer inside the [Rune.grad] that tracks its adapters, which rune
   refuses as it refuses the capture of the adapters. *)
let test_jit_refuses =
  let captured = "the function captures a value Rune.grad traces" in
  refusals "Rune.jit raises at its trace"
    [
      refuses "a function that returns an adapted model"
        ("Rune.jit: " ^ sentence "w")
        (fun () ->
          Compiled.here ();
          let layer, l, _ = square_layer () in
          let adapt l = adapted_layer ~scale:scale8 layer l in
          Rune.jit T.(lora64 @-> returns linear) adapt l);
      refuses "an adapted model captured inside the Rune.grad of its adapters"
        ("Rune.jit: " ^ captured ^ "; pass it as an argument")
        (fun () ->
          Compiled.here ();
          let layer, l, x = square_layer () in
          let objective l =
            let p = adapted_layer ~scale:scale8 layer l in
            let read x = Linear.apply p x in
            loss (Rune.jit T.(tensor @-> returns tensor) read x)
          in
          Rune.grad lora64 objective l);
    ]

(* What [f] raises. *)
let raised f =
  match f () with _ -> fail "the reference did not raise" | exception e -> e

let test_raises_as_nx () =
  let layer, l, _ = square_layer () in
  let p = adapted_layer ~scale:scale8 layer l in
  let wide = normal 45 [| 2; 5 |] in
  raises ~msg:"Linear.apply, an x of another extent, as without an adapter"
    (raised (fun () -> Linear.apply layer wide))
    (fun () -> Linear.apply p wide);
  raises ~msg:"Lora.apply, an x of another extent, as Nx.matmul"
    (raised (fun () -> Nx.matmul wide (Nx.transpose l.a)))
    (fun () -> Lora.apply ~scale:scale8 l wide);
  let other = { Linear.w = Some l; b = None } in
  raises ~msg:"Lora.adapted, adapters of another structure, as Payload.map2"
    (raised (fun () ->
         T.Payload.map2 (module Linear) (fun _ w _ -> w) layer other))
    (fun () -> Lora.adapted (module Linear) ~scale:scale8 layer other);
  raises_match ~msg:"Lora.merge of an adapted matrix, as nx"
    (Exn.invalid_arg ~sub:(": " ^ sentence "w"))
    (fun () -> Lora.merge ~scale:scale8 l p.w)

(* A matrix and its input on one device, and both factors on the other: nx's
   product of the input by [a] refuses the two placements. *)
let test_factors_elsewhere () =
  let (Set d) = Lazy.force two in
  let layer, l, x = square_layer () in
  let here t = Nx.place (d.device 0) t in
  let there t = Nx.place (d.device 1) t in
  let layer = { Linear.w = here layer.w; b = Option.map here layer.b } in
  let l = { Lora.a = there l.a; b = there l.b } in
  let x = here x in
  let p = adapted_layer ~scale:scale8 layer l in
  raises
    (raised (fun () -> Nx.matmul x (Nx.transpose l.a)))
    (fun () -> Linear.apply p x)

(* An array's handle given beside a matrix that a differentiation tracks, whose
   reverse pass reads the input again: the derivative is the array's. *)
let test_handle_tracked () =
  let layer, l, x = square_layer () in
  let input ~donate = if donate then Nx.donate (Nx.copy x) else x in
  let gradients = list (pair string value) in
  let over_model name ?dropout () =
    let read ~donate layer =
      Linear.apply
        (adapted_layer ~scale:scale8 ?dropout layer l)
        (input ~donate)
    in
    let grad ~donate =
      leaves linear (Rune.grad linear (fun p -> loss (read ~donate p)) layer)
    in
    equal
      ~msg:("Rune.grad over the model" ^ name)
      gradients (grad ~donate:false) (grad ~donate:true);
    let vjp ~donate =
      let y, pullback = Rune.vjp linear T.tensor (read ~donate) layer in
      leaves linear (pullback (Nx.ones_like y))
    in
    equal
      ~msg:("Rune.vjp over the model" ^ name)
      gradients (vjp ~donate:false) (vjp ~donate:true)
  in
  over_model "" ();
  over_model ", with dropout" ~dropout:(0.5, Nx.Rng.key 9) ();
  let outer = factors 27 layer.w 1 in
  let twice ~donate inner =
    let p = adapted_layer ~scale:scale8 layer inner in
    Linear.apply (adapted_layer ~scale:scale8 p outer) (input ~donate)
  in
  let grad ~donate =
    leaves lora64 (Rune.grad lora64 (fun l -> loss (twice ~donate l)) l)
  in
  equal ~msg:"Rune.grad over the inner adapter of a matrix adapted twice"
    gradients (grad ~donate:false) (grad ~donate:true);
  let vjp ~donate =
    let y, pullback = Rune.vjp lora64 T.tensor (twice ~donate) l in
    leaves lora64 (pullback (Nx.ones_like y))
  in
  equal ~msg:"Rune.vjp over the inner adapter of a matrix adapted twice"
    gradients (vjp ~donate:false) (vjp ~donate:true)

(* A layer and an adapter of its own arrays, to end. *)
let own_layer () =
  let layer, l, x = square_layer () in
  ( T.map linear (fun _ t -> Nx.copy t) layer,
    T.map lora64 (fun _ t -> Nx.copy t) l,
    x )

let test_ended () =
  let ended = Exn.invalid_arg ~sub:"was donated" in
  let layer, l, x = own_layer () in
  let p = adapted_layer ~scale:scale8 layer l in
  ignore (T.donate lora64 l);
  raises_match ~msg:"an adapter was donated" ended (fun () -> Linear.apply p x);
  let layer, l, x = own_layer () in
  let p = adapted_layer ~scale:scale8 layer l in
  ignore (Nx.donate layer.w);
  raises_match ~msg:"the model's matrix was donated" ended (fun () ->
      Linear.apply p x);
  let layer, l, x = own_layer () in
  let p = adapted_layer ~scale:scale8 layer l in
  let read = value_of (Linear.apply p x) in
  let handle = T.donate linear p in
  equal ~msg:"the handle of a donated adapted model reads as the model did"
    value read
    (value_of (Linear.apply handle x));
  raises_match ~msg:"the model's bias, donated with the adapted model" ended
    (fun () -> Linear.apply layer x)

let test_answers () =
  let layer, l, _ = square_layer () in
  let w = (adapted_layer ~scale:scale8 layer l).w in
  equal ~msg:"Nx.shape" (array int) (Nx.shape layer.w) (Nx.shape w);
  equal ~msg:"Nx.dtype" string
    (Nx.Dtype.name (Nx.dtype layer.w))
    (Nx.Dtype.name (Nx.dtype w));
  equal ~msg:"Nx.placement" (placement ()) (Nx.placement layer.w)
    (Nx.placement w);
  satisfies ~msg:"Nx.cast to its own dtype" ~claim:"the value itself" pass
    (fun y -> y == w)
    (Nx.cast f64 w);
  equal ~msg:"Nx.zeros_like" value
    ([| 3; 3 |], Array.make 9 0.)
    (value_of (Nx.zeros_like w))

let test_save () =
  let p = adapted_at_l1 () in
  let dir = temp_dir () in
  let path = Filename.concat dir "adapted.safetensors" in
  raises
    (Invalid_argument ("Nx_io.Safetensors.encode: " ^ sentence "l1.w"))
    (fun () ->
      Nx_io_unix.save path
        (Nx_io.Safetensors.encode (Nx_io.Archive.of_value model p))
      |> Result.error_to_failure);
  equal ~msg:"the files of the directory" (array string) [||] (Sys.readdir dir)

(* adapted computes nothing *)

(* The operations nx applies while [f ()] runs, by constructor. *)
let operations f =
  let log = ref [] in
  let rule (type r) _ ~by (op : r Nx.Prim.t) : r =
    log := Nx.Prim.name op :: !log;
    Nx.Prim.eval ~by op
  in
  let y =
    Nx.Prim.interpret ~name:"test.operations" Extent rule (fun _ -> f ())
  in
  (y, List.rev !log)

let test_no_operation () =
  let base = base () in
  let ads = adapters base in
  let p, applied =
    operations (fun () ->
        Lora.adapted (module Model) ~scale:scale8 ~dropout:(0.5, key0) base ads)
  in
  equal ~msg:"the operations of adapted" (list string) [] applied;
  let _, applied =
    operations (fun () -> Linear.apply p.l1 (normal 40 [| 3 |]))
  in
  at_least ~msg:"the operations of a read" int ~than:1 (List.length applied)

let memory = lazy (Result.get_ok (Rig.software "kaun-lora-m"))

let test_no_array () =
  let device = Lazy.force memory in
  let (module D) = Nx.devices [ device ] in
  (* The bytes [device] holds after four rounds of collection, each of which
     returns to the device what it collected. *)
  let settled () =
    for _ = 1 to 4 do
      Gc.full_major ();
      ignore (Rig.Buffer.create device 0);
      Rig.free_cache device
    done;
    Rig.allocated device
  in
  let layer = { Linear.w = Nx.place D.on (normal 46 [| 64; 64 |]); b = None } in
  let key = Nx.Rng.place D.on key0 in
  let l = Lora.make (module Linear) ~key ~ranks:(fun _ -> Some 4) f64 layer in
  let adapt () =
    Sys.opaque_identity (Lora.adapted (module Linear) ~scale:scale8 layer l)
  in
  ignore (adapt ());
  let before = settled () in
  let p = adapt () in
  equal ~msg:"the device's bytes, an adapted model alive" int before
    (settled ());
  ignore (Sys.opaque_identity p)

(* The words [f] allocates in a call, once warm. *)
let words f =
  let runs = 64 in
  for _ = 1 to runs do
    ignore (Sys.opaque_identity (f ()))
  done;
  let before = Gc.minor_words () in
  for _ = 1 to runs do
    ignore (Sys.opaque_identity (f ()))
  done;
  (Gc.minor_words () -. before) /. float_of_int runs

let product = Nx.Pattern.v "x0 i, o i -> x0 o | i"

let test_unadapted_words () =
  let layer, _, x = square_layer () in
  equal ~msg:"the words of Linear.apply and of its contraction" float_exact
    (words (fun () -> Nx.contract f64 ?init:layer.b product x layer.w))
    (words (fun () -> Linear.apply layer x))

let () =
  exit
    (run "kaun lora"
       [
         group "make"
           [
             prop ~count:300
               "each rank gives factors [r; n] and [m; r], b zero and a in \
                [-l; l), l being 1/√n stored in the dtype, drawn whatever the \
                other ranks"
               (made ~dtypes:dtype_pair) law_make;
             test_make_lies;
           ];
         group "place" [ test_place_lies ];
         group "init"
           [ prop "is make at float32" (made ~dtypes:into_float32) law_init ];
         group "reads"
           [
             prop ~count:300
               "Linear.apply of an adapted matrix is its read of the matrix \
                plus the adapter's term cast to the matrix's dtype, bit for \
                bit"
               (read ~wheres:[ Host ] ~dtypes:dtype_pair)
               (law_linear ~wheres:[ Host ]);
             prop ~count:200
               "Linear.apply of an adapted matrix on devices, the matrix \
                whole, cut along one axis or both, or a sum"
               (read ~wheres:on_devices ~dtypes:few_pairs)
               (law_linear ~wheres:on_devices);
             prop ~count:300
               "Embedding.apply of an adapted table is its rows of the table \
                plus the rows (s · b.(ids)) @ a cast to the table's dtype, bit \
                for bit"
               (rows ~wheres:[ Host ] ~dtypes:dtype_pair)
               (law_rows ~wheres:[ Host ]);
             prop ~count:200
               "Embedding.apply of an adapted table on devices, the table \
                whole, cut along one axis or both, or a sum"
               (rows ~wheres:on_devices ~dtypes:few_pairs)
               (law_rows ~wheres:on_devices);
             prop ~count:200
               "with dropout, the term reads Dropout.apply of the input under \
                the key folded with the matrix's index"
               dropped law_dropout;
             prop ~count:200
               "a matrix adapted twice is read in turn, and merged from its \
                first adapter on"
               stack law_stack;
             prop ~count:300
               "where b is zero, a read is the matrix's plus +0. wherever the \
                adapter's part is finite"
               zero law_zero_b;
             test
               "a handle given as x or ids is read as its array, and has ended \
                after the read"
               test_handles;
             test "a handle of an x that devices cut, with ~sum:true"
               test_handle_cut;
             test
               "a handle given beside a matrix that Rune.grad or Rune.vjp \
                tracks gives the array's derivative"
               test_handle_tracked;
           ];
         group "merged"
           [
             prop ~count:300
               "is merge at each adapted matrix, where the matrix lies, and \
                the model's own parameters elsewhere"
               (with_dropout (read ~wheres:[ Host ] ~dtypes:dtype_pair))
               (law_merged ~wheres:[ Host ]);
             prop ~count:200 "is merge at each adapted matrix on devices"
               (with_dropout (read ~wheres:on_devices ~dtypes:few_pairs))
               (law_merged ~wheres:on_devices);
           ];
         group "apply and merge"
           [
             prop ~count:300 "are the compositions of nx their docs state"
               (read ~wheres:[ Host ] ~dtypes:dtype_pair)
               (law_composed ~wheres:[ Host ]);
             prop ~count:200
               "are the compositions of nx their docs state, on devices"
               (read ~wheres:on_devices ~dtypes:few_pairs)
               (law_composed ~wheres:on_devices);
             test "multiply by alpha / r, or by alpha / √r" test_by_hand;
           ];
         group "agreement"
           [
             prop ~count:300
               "at float64, a read differs from the merged matrix's within \
                nx's bounds for the functions that compose the two"
               agreement law_agrees;
           ];
         group "transformations"
           [
             test "Rune.grad of the adapters agrees with central differences"
               test_gradients;
             prop ~count:100
               "Rune.grad of the adapters on devices is the host's, within the \
                roundings of the gradient's sums"
               on_two law_gradient;
             test "Rune.jit computes what eager computes" test_jit;
             test "a compiled read drops under the key it takes as an argument"
               test_jit_dropout;
             test_constructs;
             test "Rune.vmap over stacked adapters computes each lane's read"
               test_vmap;
             test
               "an adapted model made outside Rune.grad gives its adapters a \
                zero gradient"
               test_made_outside;
           ];
         group "refusals"
           [
             test_make_refuses;
             test_adapted_refuses;
             test_one_refuses;
             test_place_refuses;
             test_donated_refuses;
             test "raise as the functions of nx they call do" test_raises_as_nx;
             test
               "a read of factors on another device than the matrix's raises \
                as Nx.matmul does"
               test_factors_elsewhere;
             test
               "a read raises once the model's matrix or an adapter has ended, \
                and the handle of a donated adapted model reads"
               test_ended;
           ];
         group "adapted matrices"
           [
             test
               "answer their shape, dtype and placement, and the functions of \
                nx that apply no operation"
               test_answers;
             test_nx_refuses;
             test_rune_refuses;
             test_jit_refuses;
             test "Nx_io.Safetensors.encode raises and leaves no file" test_save;
           ];
         group "adapted computes nothing"
           [
             test "applies no operation of nx" test_no_operation;
             test "leaves a device's bytes as they were" test_no_array;
             test
               "Linear.apply of a matrix without an adapter allocates the \
                words of its contraction"
               test_unadapted_words;
           ];
       ])
