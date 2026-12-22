(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Nx_array.Dtype

let strf = Printf.sprintf
let dname (D.Any d) = D.name d

let monoid_name : Nx_kernel.monoid -> string = function
  | Sum -> "sum"
  | Prod -> "prod"
  | Max -> "max"
  | Min -> "min"

let ints sep xs = String.concat sep (List.map string_of_int xs)
let dims shape = ints "x" (Array.to_list shape)
let layout_name = function `K -> "k" | `Free -> "f"

let contract dt ~acc ~out ~batch ~m ~n ~k ~la ~lb =
  strf "contract %s %s %s %d %d %d %d %s%s" (dname dt) (dname acc) (dname out)
    batch m n k (layout_name la) (layout_name lb)

let reduce dt monoid shape ~axes =
  strf "reduce %s %s %s %s" (dname dt) (monoid_name monoid) (dims shape)
    (ints "," axes)

let scan dt monoid shape ~axis =
  strf "scan %s %s %s %d" (dname dt) (monoid_name monoid) (dims shape) axis

let loop op dt shape = strf "loop %s %s %s" op (dname dt) (dims shape)

let sort dt shape ~axis ~descending ~k ~range =
  strf "sort %s %s %d %b %d %d" (dname dt) (dims shape) axis descending
    (Option.value k ~default:(-1))
    (Option.value range ~default:0)

let unique ~n ~w ~range =
  strf "unique %d %d %d" n w (Option.value range ~default:0)

let move op dt = strf "move %s %s" op (dname dt)

let fft kind dt shape ~axes =
  strf "fft %s %s %s %s" kind (dname dt) (dims shape) (ints "," axes)

let attention dt ~b ~hq ~hk ~tq ~tk ~d ~mask =
  strf "attention %s %d %d %d %d %d %d %s" (dname dt) b hq hk tq tk d mask

(* Matrix routines *)

type routine = Lu | Qr | Chol | Solve | Eigh | Svd | Eig
type vectors = Values | Vectors | Complete

type matrix = {
  routine : routine;
  vectors : vectors;
  dtype : D.any;
  b : int;
  m : int;
  n : int;
  k : int;
  name : string;
  spec : string;
  flops : float;
}

let routine_name = function
  | Lu -> "lu"
  | Qr -> "qr"
  | Chol -> "chol"
  | Solve -> "solve"
  | Eigh -> "eigh"
  | Svd -> "svd"
  | Eig -> "eig"

let vectors_name = function
  | Values -> "values"
  | Vectors -> "vectors"
  | Complete -> "complete"

(* Work is LAPACK's count of the factorisation's flops (qr's without forming q,
   eigh's tridiagonal reduction, svd's bidiagonal one, eig's Hessenberg QR at 10
   n^3), real flops on complex matrices. *)
let matrix ?(vectors = Vectors) r (D.Any d as dt) shape =
  let short = function
    | D.Any D.Float32 -> "f32"
    | D.Any D.Float64 -> "f64"
    | D.Any D.Complex64 -> "c64"
    | D.Any D.Complex128 -> "c128"
    | _ -> invalid_arg "Nx_bench_spec.matrix: unsupported dtype"
  in
  let mode =
    match (r, vectors) with
    | (Eigh | Svd | Eig), Values -> "-values"
    | Svd, Complete -> "-complete"
    | _ -> ""
  in
  let name =
    strf "linalg/%s/%s/%s%s" (routine_name r) (short dt) (dims shape) mode
  in
  let b = shape.(0) in
  let m = shape.(1) in
  let n = if Array.length shape > 2 then shape.(2) else m in
  let k = Int.min m n in
  let cx = if D.is D.Complex d then 4. else 1. in
  let fm = float m and fn = float n and fk = float k in
  let flops =
    float b *. cx
    *.
    match r with
    | Lu ->
        2.
        *. ((fm *. fn *. fk)
           -. ((fm +. fn) *. fk *. fk /. 2.)
           +. (fk *. fk *. fk /. 3.))
    | Qr -> (2. *. Float.max fm fn *. fk *. fk) -. (2. *. fk *. fk *. fk /. 3.)
    | Chol -> fm *. fm *. fm /. 3.
    | Solve -> fm *. fm *. fn
    | Eigh -> 4. *. fm *. fm *. fm /. 3.
    | Svd -> 4. *. fm *. fn *. fk
    | Eig -> 10. *. fm *. fm *. fm
  in
  let spec =
    strf "matrix %s %s %s %s" (routine_name r) (dname dt) (dims shape)
      (vectors_name vectors)
  in
  { routine = r; vectors; dtype = dt; b; m; n; k; name; spec; flops }

let matrices =
  let open D in
  let f32 = Any Float32 and f64 = Any Float64 in
  let c64 = Any Complex64 and c128 = Any Complex128 in
  let batched =
    List.concat_map
      (fun dt ->
        List.concat_map
          (fun (b, n) ->
            [
              matrix Lu dt [| b; n; n |];
              matrix Qr dt [| b; n; n |];
              matrix Chol dt [| b; n |];
              matrix Solve dt [| b; n; n |];
            ])
          [ (65536, 8); (4096, 32); (64, 256) ])
      [ f32; f64; c64; c128 ]
  in
  let single = [| 1; 4096; 4096 |] and single8 = [| 1; 8192; 8192 |] in
  let tall = [| 1; 65536; 64 |] in
  batched
  @ [
      matrix Lu f32 single;
      matrix Chol f32 [| 1; 4096 |];
      matrix Qr f32 single;
      matrix Solve f32 single;
      matrix Solve f32 [| 1; 4096; 1 |];
      matrix Lu f32 single8;
      matrix Chol f32 [| 1; 8192 |];
      matrix Qr f32 single8;
      matrix Qr f32 tall;
      matrix Lu f64 single;
      matrix Chol f64 [| 1; 4096 |];
      matrix Qr f64 single;
      matrix Solve f64 single;
      matrix Solve f64 [| 1; 4096; 1 |];
      matrix Lu f64 single8;
      matrix Chol f64 [| 1; 8192 |];
      matrix Qr f64 single8;
      matrix Qr f64 tall;
      matrix Lu c64 single;
      matrix Chol c64 [| 1; 4096 |];
      matrix Qr c64 single;
      matrix Qr c64 tall;
      matrix Qr c128 tall;
      (* Complex packs in chain products and panels over a long axis. *)
      matrix Lu c64 [| 1; 1024; 1024 |];
      matrix Qr f32 [| 1; 2048; 1024 |];
    ]
  @ [
      matrix Eigh f32 [| 16384; 8; 8 |];
      matrix Eigh f64 [| 16384; 8; 8 |];
      matrix Eigh c64 [| 16384; 8; 8 |];
      matrix ~vectors:Values Eigh f32 [| 16384; 8; 8 |];
      matrix Eigh f32 [| 1024; 32; 32 |];
      matrix Eigh f64 [| 1024; 32; 32 |];
      matrix Eigh c128 [| 1024; 32; 32 |];
      matrix Eigh f32 [| 64; 256; 256 |];
      matrix Eigh f64 [| 64; 256; 256 |];
      matrix ~vectors:Values Eigh f32 [| 64; 256; 256 |];
      matrix Eigh f32 [| 1; 2048; 2048 |];
      matrix Eigh f64 [| 1; 2048; 2048 |];
      matrix Eigh c64 [| 1; 2048; 2048 |];
      matrix Eigh f32 single;
      matrix ~vectors:Values Eigh f32 single;
      matrix Svd f32 [| 16384; 8; 8 |];
      matrix Svd f64 [| 16384; 8; 8 |];
      matrix Svd c64 [| 16384; 8; 8 |];
      matrix ~vectors:Values Svd f32 [| 16384; 8; 8 |];
      matrix Svd f32 [| 1024; 32; 32 |];
      matrix Svd c64 [| 1024; 32; 32 |];
      matrix ~vectors:Complete Svd f32 [| 1024; 32; 32 |];
      matrix Svd f32 [| 64; 256; 256 |];
      matrix Svd f64 [| 64; 256; 256 |];
      matrix ~vectors:Values Svd f32 [| 64; 256; 256 |];
      matrix ~vectors:Values Svd f32 [| 1; 2048; 2048 |];
      matrix Svd f32 tall;
      matrix Svd f64 tall;
      matrix ~vectors:Values Svd f32 tall;
      matrix Eig f32 [| 16384; 8; 8 |];
      matrix Eig f32 [| 1024; 32; 32 |];
      matrix Eig c64 [| 1024; 32; 32 |];
      matrix Eig f64 [| 1024; 32; 32 |];
      matrix ~vectors:Values Eig f32 [| 1024; 32; 32 |];
      matrix Eig f32 [| 64; 256; 256 |];
    ]
