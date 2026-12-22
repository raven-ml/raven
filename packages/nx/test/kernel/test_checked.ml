(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* {!Nx_checked}, which nx's and rune's suites run their sets on: each kernel
   takes a call that fits and refuses the calls beside it that do not, by a
   shape, a dtype, a count, an attribute or a destination's layout. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype
module M = Nx_array.Move
module P = Nx_kernel.Prog
module K = Nx_checked.Make (Nx_cpu)

let f32 = D.Float32
let f64 = D.Float64
let i64 = D.Int64
let c64 = D.Complex64
let c128 = D.Complex128

(* Zeros of [dt] and shape [s]. *)
let z (type v s) (dt : (v, s) D.t) s : (v, s) A.t =
  let dst = A.create Rig.host dt (Iarray.of_array s) in
  equal Elements.answer A.Done (Nx_cpu.assemble ~fill:(D.zero dt) ~dst [||]);
  dst

(* Zeros of shape [s] whose last axis steps two elements. *)
let strided dt s =
  let last = Array.length s - 1 in
  let wide = Array.mapi (fun i n -> if i = last then 2 * n else n) s in
  let every i n =
    if i = last then { M.start = 0; count = n; step = 2 }
    else { M.start = 0; count = n; step = 1 }
  in
  Option.get
    (A.move (M.Slice (Iarray.of_array (Array.mapi every s))) (z dt wide))

let f s = z f32 s
let i s = z i64 s

let pad ?(windows = [||]) lo =
  let none = Iarray.of_array (Array.map (fun _ -> 0) lo) in
  {
    Nx_kernel.lo = Iarray.of_array lo;
    hi = none;
    interior = none;
    windows = Iarray.of_array windows;
  }

let plain x = Nx_kernel.Plain x

(* The program that gives its one float32 operand. *)
let same = P.v ~ins:[| D.Any f32 |] [| P.In 0 |] ~outs:[| 0 |]

(* The program that gives its one int8 operand. *)
let bytes = P.v ~ins:[| D.Any D.Int8 |] [| P.In 0 |] ~outs:[| 0 |]

(* The program of no operand that gives its coordinate along [axis]. *)
let coord axis = P.v ~ins:[||] [| P.Coord axis |] ~outs:[| 0 |]
let truth = P.Const (D.Any D.Bool, P.bits D.Bool true)

(* The pair's program that gives the score and hides and drops nothing. *)
let scores = P.v ~ins:[| D.Any f32 |] [| P.In 0; truth |] ~outs:[| 1; 0; 1 |]
let sum = (Nx_kernel.Monoid Sum, 0)
let operand ?scale x = { Nx_kernel.array = A.Any x; scale }

let map p dsts loads () =
  K.map p ~dsts:(Iarray.of_list dsts) (Iarray.of_list loads)

let reduce ?(axes = [| 1 |]) ?(rs = [ sum ]) dsts loads () =
  K.reduce same ~shape:[| 2; 3 |] ~axes:(Iarray.of_array axes)
    (Iarray.of_list rs) ~dsts:(Iarray.of_list dsts) (Iarray.of_list loads)

let scan ?carry ?(axis = 1) ?(r = sum) dsts loads () =
  K.scan ?carry same ~axis r ~dsts:(Iarray.of_list dsts) (Iarray.of_list loads)

let gather ?(axis = 0) dst idx x () = K.gather ~axis ~dst idx x
let ranges dst starts ends x () = K.gather_ranges ~dst ~starts ~ends x

let scatter ?(axis = 0) c dst into idx u () =
  K.scatter c ~unique:false ~axis ~dst ~into idx u

let sort ?(axis = 0) values positions x () =
  K.sort ~axis ~descending:false ~values ~positions x

let unique ids first counts count keys () =
  K.unique ~ids ~first ~counts ~count keys

let assemble dst start x () =
  K.assemble ~fill:0. ~dst [| ([| { M.start; count = 2; step = 1 } |], x) |]

let contract ?(acc = D.Any f32) ?init ?segments ?scale ?(b = f [| 3; 4 |]) dst
    () =
  K.contract ~batch:[||]
    ~contracting:[| (1, 0) |]
    ~segments ~acc ~dst ~init
    (operand ?scale (f [| 2; 3 |]))
    (operand b)

let c2c ?(axes = [| 0 |]) dst x () =
  K.c2c Forward ~axes:(Iarray.of_array axes) ~dst x

let r2c dst x () = K.r2c ~axes:[| 0 |] ~dst x
let c2r dst x () = K.c2r ~axes:[| 0 |] ~dst x
let cholesky dst a () = K.cholesky Lower ~dst a
let lu lu pivots perm a () = K.lu ~lu ~pivots ~perm a
let qr q r a () = K.qr ~q ~r a
let svd ?vectors s a () = K.svd ~s ?vectors a
let eigh ?v w a () = K.eigh ~w ?v a
let eig ?v w a () = K.eig ~w ?v a

let solve dst a b () =
  K.solve_triangular Lower ~adjoint:false ~unit_diagonal:false ~dst a b

let attention ?lengths ?(p = scores) ?(tk = 2) ?(loads = []) o lse () =
  K.attention p ~scale:1. ~o ~lse ?lengths
    (f [| 1; 3; 1 |])
    (Dense { k = f [| 1; 2; 1 |]; v = f [| 1; tk; 1 |] })
    (Iarray.of_list loads)

(* [call x x], [x] an array both written and read. *)
let onto x call () = call x x ()

(* Each kernel's call that fits, then calls that do not, by what does not. *)
let kernels =
  let any x = A.Any x in
  let sq = f [| 2; 2 |] and v = f [| 2 |] and iv = i [| 2 |] in
  [
    ( "map",
      map same [ any (f [| 2; 3 |]) ] [ plain (f [| 2; 3 |]) ],
      [
        ("a load's shape", map same [ any (f [| 2; 3 |]) ] [ plain sq ]);
        ("a load's dtype", map same [ any v ] [ plain (z f64 [| 2 |]) ]);
        ("a destination's dtype", map same [ any (z f64 [| 2 |]) ] [ plain v ]);
        ("loads", map same [ any v ] []);
        ("destinations", map same [ any v; any (f [| 2 |]) ] [ plain v ]);
        ("a coordinate", map (coord 1) [ any iv ] []);
        ( "a padded load's shape",
          map same
            [ any (f [| 2 |]) ]
            [ Padded { x = v; fill = 0.; pad = pad [| 1 |] } ] );
        ( "a fill its dtype does not hold",
          map bytes
            [ any (z D.Int8 [| 3 |]) ]
            [ Padded { x = z D.Int8 [| 2 |]; fill = 128; pad = pad [| 1 |] } ]
        );
        ( "a padded load written",
          onto v (fun d x ->
              map same [ any d ] [ Padded { x; fill = 0.; pad = pad [| 0 |] } ])
        );
      ] );
    ( "reduce",
      reduce [ any v ] [ plain (f [| 2; 3 |]) ],
      [
        ("a load's shape", reduce [ any v ] [ plain (f [| 3; 2 |]) ]);
        ( "a destination's shape",
          reduce [ any (f [| 3 |]) ] [ plain (f [| 2; 3 |]) ] );
        ("a load's dtype", reduce [ any v ] [ plain (z f64 [| 2; 3 |]) ]);
        ("an axis", reduce ~axes:[| 2 |] [ any v ] [ plain (f [| 2; 3 |]) ]);
        ("no reduction", reduce ~rs:[] [] [ plain (f [| 2; 3 |]) ]);
        ( "an output",
          reduce ~rs:[ (Monoid Sum, 1) ] [ any v ] [ plain (f [| 2; 3 |]) ] );
        ( "a position's dtype",
          reduce
            ~rs:[ (Arg Max, 0) ]
            [ any v; any (f [| 2 |]) ]
            [ plain (f [| 2; 3 |]) ] );
        ( "an operand written",
          onto
            (f [| 2; 3 |])
            (fun d x -> reduce ~axes:[||] [ any d ] [ plain x ]) );
      ] );
    ( "scan",
      scan
        ~carry:(any (f [| 2; 1 |]))
        [ any (f [| 2; 3 |]) ]
        [ plain (f [| 2; 3 |]) ],
      [
        ("a load's shape", scan [ any (f [| 2; 3 |]) ] [ plain sq ]);
        ("an axis", scan ~axis:2 [ any (f [| 2; 3 |]) ] [ plain (f [| 2; 3 |]) ]);
        ( "a carry's shape",
          scan
            ~carry:(any (f [| 3; 1 |]))
            [ any (f [| 2; 3 |]) ]
            [ plain (f [| 2; 3 |]) ] );
        ( "a carry's dtype",
          scan
            ~carry:(any (z f64 [| 2; 1 |]))
            [ any (f [| 2; 3 |]) ]
            [ plain (f [| 2; 3 |]) ] );
        ( "an operand written",
          onto (f [| 2; 3 |]) (fun d x -> scan [ any d ] [ plain x ]) );
      ] );
    ( "gather",
      gather v iv (f [| 5 |]),
      [
        ("a destination's shape", gather (f [| 3 |]) iv (f [| 5 |]));
        ("an axis", gather ~axis:1 v iv (f [| 5 |]));
        ("a layout", gather (strided f32 [| 2 |]) iv (f [| 5 |]));
        ("an operand written", onto v (fun d x -> gather d iv x));
      ] );
    ( "gather_ranges",
      ranges (f [| 4 |]) iv iv (f [| 5 |]),
      [
        ("the ends' shape", ranges (f [| 4 |]) iv (i [| 3 |]) (f [| 5 |]));
        ("a destination's shape", ranges sq iv iv (f [| 5 |]));
        ("a layout", ranges (strided f32 [| 4 |]) iv iv (f [| 5 |]));
      ] );
    ( "scatter",
      scatter Add (f [| 5 |]) (f [| 5 |]) iv v,
      [
        ("a destination's shape", scatter Set (f [| 4 |]) (f [| 5 |]) iv v);
        ( "the updates' shape",
          scatter Set (f [| 5 |]) (f [| 5 |]) iv (f [| 3 |]) );
        ( "an Add of booleans",
          scatter Add (z D.Bool [| 5 |]) (z D.Bool [| 5 |]) iv
            (z D.Bool [| 2 |]) );
        ("a layout", scatter Set (strided f32 [| 5 |]) (f [| 5 |]) iv v);
        ( "the updates written",
          onto v (fun d u -> scatter Set d (f [| 2 |]) iv u) );
      ] );
    ( "sort",
      sort v iv (f [| 5 |]),
      [
        ("the positions' shape", sort v (i [| 3 |]) (f [| 5 |]));
        ("more than the axis", sort (f [| 6 |]) (i [| 6 |]) (f [| 5 |]));
        ("an axis", sort ~axis:1 v iv (f [| 5 |]));
        ("the values' layout", sort (strided f32 [| 2 |]) iv (f [| 5 |]));
        ("the positions' layout", sort v (strided i64 [| 2 |]) (f [| 5 |]));
        ("an operand written", onto v (fun d x -> sort d iv x));
      ] );
    ( "unique",
      unique (i [| 3 |]) (i [| 2 |]) (i [| 2 |]) (i [||]) (i [| 3; 1 |]),
      [
        ( "the keys' rank",
          unique (i [| 3 |]) (i [| 2 |]) (i [| 2 |]) (i [||]) (i [| 3 |]) );
        ( "the ids' shape",
          unique (i [| 2 |]) (i [| 2 |]) (i [| 2 |]) (i [||]) (i [| 3; 1 |]) );
        ( "the counts' shape",
          unique (i [| 3 |]) (i [| 2 |]) (i [| 1 |]) (i [||]) (i [| 3; 1 |]) );
        ( "a layout",
          unique (strided i64 [| 3 |]) (i [| 2 |]) (i [| 2 |]) (i [||])
            (i [| 3; 1 |]) );
      ] );
    ( "assemble",
      assemble (f [| 5 |]) 3 v,
      [
        ("a piece past the end", assemble (f [| 5 |]) 4 v);
        ("a piece's shape", assemble (f [| 5 |]) 0 (f [| 3 |]));
        ("a layout", assemble (strided f32 [| 5 |]) 0 v);
        ( "a fill its dtype does not hold",
          fun () -> K.assemble ~fill:128 ~dst:(z D.Int8 [| 5 |]) [||] );
      ] );
    ( "fold",
      (fun () -> K.fold (pad [| 1 |]) ~dst:v (f [| 3 |])),
      [
        ("an operand's shape", fun () -> K.fold (pad [| 1 |]) ~dst:v v);
        ( "booleans",
          fun () ->
            K.fold (pad [| 1 |]) ~dst:(z D.Bool [| 2 |]) (z D.Bool [| 3 |]) );
        ( "a layout",
          fun () -> K.fold (pad [| 1 |]) ~dst:(strided f32 [| 2 |]) (f [| 3 |])
        );
      ] );
    ( "contract",
      contract ~init:(f [| 2; 4 |]) (f [| 2; 4 |]),
      [
        ("a destination's shape", contract (f [| 4; 2 |]));
        ("the contracted extents", contract ~b:(f [| 2; 4 |]) (f [| 2; 4 |]));
        ("init's shape", contract ~init:(f [| 4; 2 |]) (f [| 2; 4 |]));
        ("the accumulator", contract ~acc:(D.Any D.Float16) (f [| 2; 4 |]));
        ( "the ids' shape",
          contract
            ~segments:(Contracting { ids = i [| 2 |]; groups = 2; pair = 0 })
            (f [| 2; 2; 4 |]) );
        ("a layout", contract (strided f32 [| 2; 4 |]));
        ( "a scale of an integer accumulator",
          contract ~acc:(D.Any D.Int32)
            ~scale:(Nx_kernel.Value (f [| 2; 1 |]))
            (f [| 2; 4 |]) );
        ( "an operand written",
          onto
            (f [| 3; 4 |])
            (fun d b () ->
              K.contract ~batch:[||]
                ~contracting:[| (1, 0) |]
                ~segments:None ~acc:(D.Any f32) ~dst:d ~init:None
                (operand (f [| 3; 3 |]))
                (operand b)) );
      ] );
    ( "c2c",
      c2c (z c64 [| 4 |]) (z c64 [| 4 |]),
      [
        ("a destination's shape", c2c (z c64 [| 3 |]) (z c64 [| 4 |]));
        ("an axis", c2c ~axes:[| 1 |] (z c64 [| 4 |]) (z c64 [| 4 |]));
        ("no axis", c2c ~axes:[||] (z c64 [| 4 |]) (z c64 [| 4 |]));
        ("a layout", c2c (strided c64 [| 4 |]) (z c64 [| 4 |]));
        ("an operand written", onto (z c64 [| 4 |]) (fun d x -> c2c d x));
      ] );
    ( "r2c",
      r2c (z c64 [| 3 |]) (f [| 4 |]),
      [
        ("a destination's shape", r2c (z c64 [| 4 |]) (f [| 4 |]));
        ("a precision", r2c (z c128 [| 3 |]) (f [| 4 |]));
        ("a layout", r2c (strided c64 [| 3 |]) (f [| 4 |]));
      ] );
    ( "c2r",
      c2r (f [| 4 |]) (z c64 [| 3 |]),
      [
        ("the bins", c2r (f [| 4 |]) (z c64 [| 4 |]));
        ("a precision", c2r (z f64 [| 4 |]) (z c64 [| 3 |]));
        ("a layout", c2r (strided f32 [| 4 |]) (z c64 [| 3 |]));
      ] );
    ( "cholesky",
      cholesky sq (f [| 2; 2 |]),
      [
        ("a matrix that is not square", cholesky (f [| 2; 3 |]) (f [| 2; 3 |]));
        ("a destination's shape", cholesky (f [| 3; 3 |]) sq);
        ("a dtype", cholesky (z D.Float16 [| 2; 2 |]) (z D.Float16 [| 2; 2 |]));
        ("a layout", cholesky (strided f32 [| 2; 2 |]) sq);
        ("an operand written", onto sq cholesky);
      ] );
    ( "lu",
      lu (f [| 2; 2 |]) iv (i [| 2 |]) sq,
      [
        ("the pivots' shape", lu (f [| 2; 2 |]) (i [| 3 |]) iv sq);
        ("the permutation's shape", lu (f [| 2; 2 |]) iv (i [| 3 |]) sq);
        ( "a dtype",
          lu (z D.Float16 [| 2; 2 |]) iv (i [| 2 |]) (z D.Float16 [| 2; 2 |]) );
        ("a layout", lu (f [| 2; 2 |]) (strided i64 [| 2 |]) iv sq);
      ] );
    ( "qr",
      qr (f [| 3; 2 |]) sq (f [| 3; 2 |]),
      [
        ( "a reduced q beside a complete r",
          qr (f [| 3; 2 |]) (f [| 3; 2 |]) (f [| 3; 2 |]) );
        ( "a dtype",
          qr
            (z D.Float16 [| 2; 2 |])
            (z D.Float16 [| 2; 2 |])
            (z D.Float16 [| 2; 2 |]) );
        ("a layout", qr (f [| 3; 2 |]) (strided f32 [| 2; 2 |]) (f [| 3; 2 |]));
      ] );
    ( "svd",
      svd ~vectors:(~u:(f [| 3; 2 |]), ~vh:sq) v (f [| 3; 2 |]),
      [
        ("the values' shape", svd (f [| 3 |]) (f [| 3; 2 |]));
        ( "a vector's shape",
          svd ~vectors:(~u:(f [| 3; 2 |]), ~vh:(f [| 3; 3 |])) v (f [| 3; 2 |])
        );
        ("a precision", svd (z f64 [| 2 |]) (f [| 3; 2 |]));
        ("a layout", svd (strided f32 [| 2 |]) (f [| 3; 2 |]));
      ] );
    ( "eigh",
      eigh ~v:(f [| 2; 2 |]) v sq,
      [
        ("the values' shape", eigh (f [| 3 |]) sq);
        ("a vector's shape", eigh ~v:(f [| 2; 3 |]) v sq);
        ("a precision", eigh (z f64 [| 2 |]) sq);
        ("a layout", eigh (strided f32 [| 2 |]) sq);
      ] );
    ( "eig",
      eig ~v:(z c64 [| 2; 2 |]) (z c64 [| 2 |]) sq,
      [
        ("the values' shape", eig (z c64 [| 3 |]) sq);
        ("a vector's shape", eig ~v:(z c64 [| 2; 3 |]) (z c64 [| 2 |]) sq);
        ("a precision", eig (z c128 [| 2 |]) sq);
        ("a layout", eig (strided c64 [| 2 |]) sq);
      ] );
    ( "solve_triangular",
      solve (f [| 2; 3 |]) sq (f [| 2; 3 |]),
      [
        ("a destination's shape", solve sq sq (f [| 2; 3 |]));
        ("the right-hand sides' rows", solve (f [| 3; 3 |]) sq (f [| 3; 3 |]));
        ( "a dtype",
          solve
            (z D.Float16 [| 2; 2 |])
            (z D.Float16 [| 2; 2 |])
            (z D.Float16 [| 2; 2 |]) );
        ("a layout", solve (strided f32 [| 2; 3 |]) sq (f [| 2; 3 |]));
      ] );
    ( "attention",
      attention (f [| 1; 3; 1 |]) (f [| 1; 3 |]),
      [
        ("o's shape", attention (f [| 1; 2; 1 |]) (f [| 1; 3 |]));
        ("lse's shape", attention (f [| 1; 3; 1 |]) (f [| 1; 2 |]));
        ("the values' keys", attention ~tk:3 (f [| 1; 3; 1 |]) (f [| 1; 3 |]));
        ( "the lengths' shape",
          attention ~lengths:iv (f [| 1; 3; 1 |]) (f [| 1; 3 |]) );
        ( "a load no operand reads",
          attention
            ~loads:[ any (f [| 1; 3; 2 |]) ]
            (f [| 1; 3; 1 |])
            (f [| 1; 3 |]) );
        ( "a program's outputs",
          attention ~p:same (f [| 1; 3; 1 |]) (f [| 1; 3 |]) );
        ("o's dtype", attention (z f64 [| 1; 3; 1 |]) (f [| 1; 3 |]));
        ("a layout", attention (strided f32 [| 1; 3; 1 |]) (f [| 1; 3 |]));
      ] );
  ]

let refuses call =
  raises_match
    (function Nx_checked.Unfit _ -> true | _ -> false)
    (fun () -> ignore (call ()))

let () =
  exit
    (run "Nx_checked"
       [
         cases
           ~id:(fun (name, _, _) -> name)
           "takes a call that fits" kernels
           (fun (_, fits, _) -> equal Elements.answer A.Done (fits ()));
         group "refuses a call for"
           (List.map
              (fun (name, _, misfits) ->
                cases ~id:fst name misfits (fun (_, c) -> refuses c))
              kernels);
       ])
