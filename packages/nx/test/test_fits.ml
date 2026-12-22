(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx decides that a call fits its kernel, which trusts it. Each way nx calls a
   kernel on one device runs here on a set whose kernels raise on a call that
   does not fit ({!Nx_support.devices}), and gives the bits {!Nx.Host}
   computes. *)

open Windtrap
module D = Nx_array.Dtype
module L = Nx_array.Layout
module M = Nx_array.Move
module P = Nx_kernel.Prog
module S = (val Nx_support.devices [ Rig.host ])

type value = V : ('v, 's, 'd) Nx.t -> value
type row = { name : string; call : 'd. 'd Nx.Placement.t -> value list }

(* The results of [op], in order. *)
let prim (type r) (op : r Nx.Prim.t) =
  let ys = ref [] in
  Nx.Prim.iter_results
    (fun y -> ys := V y :: !ys)
    op
    (Nx.Prim.eval ~by:"test" op);
  List.rev !ys

let f32 = Nx.float32
let on at dt s xs = Nx.place at (Nx.create dt s xs)
let ints at s xs = on at Nx.int64 s (Array.map Int64.of_int xs)

(* A float32 of shape [s]: 1, 2, … in C order. *)
let ramp at s =
  let n = Array.fold_left ( * ) 1 s in
  on at f32 s (Array.init n (fun i -> Float.of_int (i + 1)))

let complex at s =
  let n = Array.fold_left ( * ) 1 s in
  on at Nx.complex64 s
    (Array.init n (fun i -> { Complex.re = Float.of_int i; im = 1. }))

let definite at = on at f32 [| 2; 2 |] [| 4.; 1.; 1.; 3. |]
let tall at = on at f32 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 7. |]
let load = P.identity D.Float32
let grid = L.contiguous [| 2; 3 |]

(* Windows of two along an axis of three padded by one element on each side. *)
let pad : Nx_kernel.pad =
  {
    lo = [| 1 |];
    hi = [| 1 |];
    interior = [| 0 |];
    windows = [| { axis = 0; size = 2; step = 1; dilation = 1 } |];
  }

let loops =
  [
    {
      name = "a map of two results";
      call =
        (fun at ->
          let prog =
            P.v ~ins:load.ins
              [| In 0; Op2 (Binary Add, 0, 0); Op1 (Unary Exp, D.Any f32, 0) |]
              ~outs:[| 1; 2 |]
          in
          let loads : _ Nx.Prim.load iarray =
            [| Plain (ramp at [| 2; 3 |]) |]
          in
          prim
            (Map { layout = grid; prog; outs = [ f32; f32 ]; loads; at = None }));
    };
    {
      name = "a map of a padded load";
      call =
        (fun at ->
          let loads : _ Nx.Prim.load iarray =
            [| Padded { x = ramp at [| 3 |]; fill = 0.; pad } |]
          in
          prim
            (Map
               {
                 layout = L.contiguous [| 4; 2 |];
                 prog = load;
                 outs = [ f32 ];
                 loads;
                 at = None;
               }));
    };
    {
      name = "a reduction of every kind";
      call =
        (fun at ->
          prim
            (Reduce
               {
                 layout = grid;
                 axes = [| 1 |];
                 prog = load;
                 reductions =
                   [
                     Monoid (Sum, 0, f32);
                     Logsumexp (0, f32);
                     Moments (0, f32);
                     Arg (Max, 0, f32);
                   ];
                 loads = [| Plain (ramp at [| 2; 3 |]) |];
                 at = None;
               }));
    };
    {
      name = "a scan";
      call =
        (fun at ->
          prim
            (Scan
               {
                 layout = grid;
                 axis = 1;
                 prog = load;
                 reduction = Moments (0, f32);
                 loads = [| Plain (ramp at [| 2; 3 |]) |];
                 carry = None;
                 at = None;
               }));
    };
    {
      name = "a scan from a carry";
      call =
        (fun at ->
          prim
            (Scan
               {
                 layout = grid;
                 axis = 1;
                 prog = load;
                 reduction = Monoid (Sum, 0, f32);
                 loads = [| Plain (ramp at [| 2; 3 |]) |];
                 carry = Some (Any (ramp at [| 2; 1 |]));
                 at = None;
               }));
    };
  ]

let contraction (type d) ?(contracting : (int * int) iarray = [| (1, 0) |])
    ?init ?a_scale ?b_scale ?segments (a : (_, _, d) Nx.t) (b : (_, _, d) Nx.t)
    =
  prim
    (Contract
       {
         batch = [||];
         contracting;
         acc = D.Any f32;
         out = f32;
         a;
         b;
         init;
         a_scale;
         b_scale;
         segments;
         sum = false;
       })

let contractions =
  [
    {
      name = "a contraction from init, both operands scaled";
      call =
        (fun at ->
          contraction
            ~init:(ramp at [| 2; 3 |])
            ~a_scale:(Value (ramp at [| 2; 1 |]))
            ~b_scale:(Exponent (on at Nx.uint8 [| 1; 3 |] [| 126; 127; 128 |]))
            (ramp at [| 2; 4 |])
            (ramp at [| 4; 3 |]));
    };
    {
      name = "a contraction of rows by group";
      call =
        (fun at ->
          contraction
            ~contracting:[| (1, 1) |]
            ~segments:
              (Rows { ids = ints at [| 2 |] [| 1; 0 |]; a_axis = 0; b_axis = 0 })
            (ramp at [| 2; 4 |])
            (ramp at [| 2; 4; 3 |]));
    };
    {
      name = "a contraction by segments";
      call =
        (fun at ->
          contraction
            ~segments:
              (Contracting
                 {
                   ids = ints at [| 4 |] [| 0; 0; 1; 1 |];
                   groups = 2;
                   pair = 0;
                 })
            (ramp at [| 2; 4 |])
            (ramp at [| 4; 3 |]));
    };
  ]

let scatter at combine idx updates =
  prim
    (Scatter
       {
         combine;
         unique = false;
         axis = 0;
         idx;
         updates;
         into = ramp at [| 5; 2 |];
       })

(* Positions of two axes, [[2; 3; 2]], and their updates: laid out as one run,
   which the kernel's one axis views, or with the two axes swapped, which it
   takes packed. *)
let positions at =
  ints at [| 2; 3; 2 |] [| 0; 1; 2; 3; 4; 0; 1; 1; 2; 0; 4; 3 |]

let turned x = Nx.swapaxes 0 1 x

let moves =
  [
    {
      name = "a gather";
      call =
        (fun at ->
          prim
            (Gather
               {
                 axis = 0;
                 idx = ints at [| 2; 2 |] [| 0; 2; 1; 0 |];
                 x = ramp at [| 3; 2 |];
               }));
    };
    {
      name = "a gather of ranges";
      call =
        (fun at ->
          prim
            (Gather_ranges
               {
                 size = 4;
                 starts = ints at [| 2 |] [| 3; 0 |];
                 ends = ints at [| 2 |] [| 2; 4 |];
                 x = ramp at [| 5; 2 |];
               }));
    };
    {
      name = "a scatter";
      call =
        (fun at ->
          scatter at Add
            (ints at [| 3; 2 |] [| 0; 1; 1; 1; 4; 0 |])
            (ramp at [| 3; 2 |]));
    };
    {
      name = "a scatter of two axes, viewed as one";
      call = (fun at -> scatter at Add (positions at) (ramp at [| 2; 3; 2 |]));
    };
    {
      name = "a scatter of two axes, packed into one";
      call =
        (fun at ->
          scatter at Add
            (turned (positions at))
            (turned (ramp at [| 2; 3; 2 |])));
    };
    {
      name = "a sort's first two";
      call =
        (fun at ->
          prim
            (Sort
               {
                 axis = 1;
                 descending = true;
                 k = Some 2;
                 x = ramp at [| 2; 3 |];
               }));
    };
    {
      name = "a numbering of keys";
      call =
        (fun at ->
          prim (Unique { size = 3; keys = ints at [| 4; 1 |] [| 7; 5; 7; 5 |] }));
    };
    {
      name = "a fold";
      call =
        (fun at -> prim (Fold { shape = [| 3 |]; pad; x = ramp at [| 4; 2 |] }));
    };
    {
      name = "an assembly";
      call =
        (fun at ->
          let from start : M.range iarray =
            [| { start; count = 2; step = 1 } |]
          in
          prim
            (Assemble
               {
                 dtype = f32;
                 shape = [| 5 |];
                 fill = -1.;
                 pieces =
                   [ (from 0, ramp at [| 2 |]); (from 3, ramp at [| 2 |]) ];
               }));
    };
    { name = "a copy"; call = (fun at -> prim (Copy (turned (tall at)))) };
    {
      name = "a movement no view expresses";
      call = (fun at -> [ V (Nx.reshape [| 6 |] (turned (tall at))) ]);
    };
    {
      name = "a bitcast no view expresses";
      call =
        (fun at ->
          let bytes = on at Nx.uint8 [| 4; 4 |] (Array.init 16 Fun.id) in
          [ V (Nx.bitcast Nx.int32 (turned bytes)) ]);
    };
  ]

let transforms =
  [
    {
      name = "c2c";
      call =
        (fun at ->
          prim
            (Fft
               (C2c
                  {
                    direction = Forward;
                    axes = [| 0; 1 |];
                    x = complex at [| 3; 4 |];
                  })));
    };
    {
      name = "r2c";
      call =
        (fun at ->
          prim
            (Fft
               (R2c
                  {
                    dtype = Nx.complex64;
                    axes = [| 1 |];
                    x = ramp at [| 2; 5 |];
                  })));
    };
    {
      name = "c2r";
      call =
        (fun at ->
          prim
            (Fft
               (C2r
                  {
                    dtype = f32;
                    n = 5;
                    axes = [| 1 |];
                    x = complex at [| 2; 3 |];
                  })));
    };
  ]

let routines =
  let c64 = Nx.complex64 in
  [
    {
      name = "cholesky";
      call =
        (fun at ->
          prim (Linalg (Cholesky { triangle = Lower; a = definite at })));
    };
    { name = "lu"; call = (fun at -> prim (Linalg (Lu (tall at)))) };
    {
      name = "qr, complete";
      call = (fun at -> prim (Linalg (Qr { factors = Complete; a = tall at })));
    };
    {
      name = "singular values";
      call = (fun at -> prim (Linalg (Svd_values { dtype = f32; a = tall at })));
    };
    {
      name = "svd";
      call =
        (fun at ->
          prim (Linalg (Svd { factors = Reduced; dtype = f32; a = tall at })));
    };
    {
      name = "eigenvalues of a symmetric matrix";
      call =
        (fun at -> prim (Linalg (Eigh_values { dtype = f32; a = definite at })));
    };
    {
      name = "eigh";
      call = (fun at -> prim (Linalg (Eigh { dtype = f32; a = definite at })));
    };
    {
      name = "eigenvalues";
      call =
        (fun at -> prim (Linalg (Eig_values { dtype = c64; a = definite at })));
    };
    {
      name = "eig";
      call = (fun at -> prim (Linalg (Eig { dtype = c64; a = definite at })));
    };
    {
      name = "a triangular solve";
      call =
        (fun at ->
          prim
            (Linalg
               (Solve_triangular
                  {
                    triangle = Lower;
                    adjoint = false;
                    unit_diagonal = false;
                    a = definite at;
                    b = ramp at [| 2; 3 |];
                  })));
    };
  ]

(* The pair program that gives the score and hides and drops nothing. *)
let scores =
  P.v ~ins:load.ins
    [| In 0; Const (D.Any D.Bool, P.bits D.Bool true) |]
    ~outs:[| 1; 0; 1 |]

let attention at ?lengths ?starts kv =
  prim
    (Attention
       {
         prog = scores;
         scale = 0.5;
         acc = f32;
         out = f32;
         q = ramp at [| 2; 1; 3; 2 |];
         kv;
         lengths;
         starts;
         loads = [||];
       })

let attentions =
  [
    {
      name = "dense";
      call =
        (fun at ->
          attention at
            ~lengths:(ints at [| 2 |] [| 4; 2 |])
            ~starts:(ints at [| 2 |] [| 1; 0 |])
            (Dense
               { k = ramp at [| 2; 1; 4; 2 |]; v = ramp at [| 2; 1; 4; 3 |] }));
    };
    {
      name = "paged, by row";
      call =
        (fun at ->
          attention at
            (Paged
               {
                 k = ramp at [| 3; 1; 2; 2 |];
                 v = ramp at [| 3; 1; 2; 3 |];
                 table = ints at [| 1; 2 |] [| 2; 0 |];
                 rows = Some (ints at [| 2 |] [| 0; 0 |]);
               }));
    };
  ]

(* Calls nx makes without building their operation, and one that writes over its
   donated operand. *)
let direct =
  [
    {
      name = "maps of one operand";
      call =
        (fun at ->
          let x = turned (tall at) in
          [ V (Nx.exp x); V (Nx.cast Nx.int32 x) ]);
    };
    {
      name = "maps of two operands";
      call =
        (fun at ->
          let x = tall at in
          let y = Nx.broadcast_to [| 3; 2 |] (ramp at [| 2 |]) in
          [ V (Nx.add x y); V (Nx.less x y) ]);
    };
    {
      name = "maps of three operands";
      call =
        (fun at ->
          let x = tall at in
          [ V (Nx.where (Nx.less_s x 4.) x (Nx.neg x)); V (Nx.fma x x x) ]);
    };
    {
      name = "maps of a literal";
      call =
        (fun at ->
          let x = turned (tall at) in
          [ V (Nx.add_s x 2.); V (Nx.rsub_s 2. x); V (Nx.greater_s x 2.) ]);
    };
    {
      name = "a contraction from init";
      call =
        (fun at ->
          let x = tall at and init = ramp at [| 2; 2 |] in
          [ V (Nx.contract ~init f32 (Nx.Pattern.v "k i, k j -> i j | k") x x) ]);
    };
    {
      name = "a map over a donated operand";
      call = (fun at -> [ V (Nx.exp (Nx.donate (Nx.neg (tall at)))) ]);
    };
  ]

(* [x]'s dtype and shape, and its elements' bytes in C order. *)
let read (V x) =
  let a = Option.get (Nx.Repr.array ~by:"test" (Nx.place Nx.Host.on x)) in
  let form =
    Format.asprintf "%s %a" (D.name (Nx.dtype x)) Nx.pp_shape (Nx.shape x)
  in
  (form, Nx_support.bytes a)

let agrees row =
  equal
    (list (pair string (array int)))
    (List.map read (row.call Nx.Host.on))
    (List.map read (row.call S.on))

let table name rows = cases ~id:(fun row -> row.name) name rows agrees

let () =
  exit
    (run "Calls that fit"
       [
         table "loops" loops;
         table "contractions" contractions;
         table "gathers, scatters and movements" moves;
         table "transforms" transforms;
         table "routines" routines;
         table "attention" attentions;
         table "direct calls" direct;
       ])
