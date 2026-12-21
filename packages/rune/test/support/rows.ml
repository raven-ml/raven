(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

type program =
  | Rms
  | Layer
  | Softmax
  | Log_softmax
  | L2
  | Top_softmax
  | Argmax
  | Sum_dot
  | Cumsum
  | Col_divide
  | Gathered

type dtype = F : (float, 's) Nx.dtype -> dtype

type t = {
  program : program;
  dtype : dtype;
  rows : int;
  n : int;
  first : bool;
  specials : bool;
  seed : int;
}

let programs =
  [
    Rms;
    Layer;
    Softmax;
    Log_softmax;
    L2;
    Top_softmax;
    Argmax;
    Sum_dot;
    Cumsum;
    Col_divide;
    Gathered;
  ]

let name = function
  | Rms -> "rms"
  | Layer -> "layer"
  | Softmax -> "softmax"
  | Log_softmax -> "log_softmax"
  | L2 -> "l2"
  | Top_softmax -> "top_softmax"
  | Argmax -> "argmax"
  | Sum_dot -> "sum_dot"
  | Cumsum -> "cumsum"
  | Col_divide -> "col_divide"
  | Gathered -> "gathered"

let dtypes = [ F Nx.float32; F Nx.float16; F Nx.bfloat16; F Nx.float64 ]
let dtype_name (F dt) = Nx.Dtype.name dt

let pp ppf c =
  Format.fprintf ppf "%s %s %dx%d%s%s seed %d" (name c.program)
    (dtype_name c.dtype) c.rows c.n
    (if c.first then " along axis 0" else "")
    (if c.specials then " with NaN, inf, -0" else "")
    c.seed

let lengths = [ 1; 8; 16; 24; 32; 100; 2048; 2880; 4096; 4128; 8192 ]
let simd = 32
let most = 256
let held = 16

let fits n =
  n <= held
  || List.exists
       (fun t -> n mod t = 0 && n / t <= held)
       (List.init (most / simd) (fun i -> (i + 1) * simd))

let reduces = function
  | Top_softmax | Cumsum | Col_divide -> false
  | Rms | Layer | Softmax | Log_softmax | L2 | Argmax | Sum_dot | Gathered ->
      true

let gen =
  let open Gen in
  let+ program = of_list programs
  and+ dtype = of_list dtypes
  and+ rows = of_list [ 1; 4; 512 ]
  and+ n = of_list lengths
  and+ first = bool
  and+ specials = bool
  and+ seed = int_range 0 1000 in
  (* 512 rows of the longest lengths would make the suite slow, not stronger. *)
  let rows = if n > 2048 then min rows 4 else rows in
  { program; dtype; rows; n; first; specials; seed }

let examples =
  let case ?(dtype = F Nx.float32) program n =
    { program; dtype; rows = 4; n; first = false; specials = true; seed = 1 }
  in
  List.concat_map (fun p -> [ case p 2048; case p 2880; case p 8 ]) programs
  @ List.concat_map
      (fun p ->
        [
          case ~dtype:(F Nx.float16) p 2048; case ~dtype:(F Nx.bfloat16) p 2048;
        ])
      [ Rms; Softmax; Layer ]

let axis c = if c.first then 0 else 1

(* Prepare the data each program reads before tracing it. In particular,
   linspace computes the scale in float64 even at a narrower dtype. *)
let apply (type s d) c (dt : (float, s) Nx.dtype) (on : d Nx.Placement.t) :
    (float, s, d) Nx.t -> (float, s, d) Nx.t =
  let axis = axis c and axes = [ axis c ] in
  match c.program with
  | Rms ->
      let shape = if c.first then [| c.n; 1 |] else [| c.n |] in
      let scale = Nx.place on (Nx.reshape shape (Nx.linspace dt 0.5 1.5 c.n)) in
      fun x -> Nx.rms_norm ~axes ~scale x
  | Layer ->
      fun x ->
        let m = Nx.mean ~axes ~keepdims:true x in
        let v = Nx.var ~axes ~keepdims:true x in
        Nx.div (Nx.sub x m) (Nx.sqrt (Nx.add_s v 1e-5))
  | Softmax -> fun x -> Nx.softmax ~axes x
  | Log_softmax -> fun x -> Nx.log_softmax ~axes x
  | L2 ->
      fun x -> Nx.div x (Nx.sqrt (Nx.sum ~axes ~keepdims:true (Nx.square x)))
  | Top_softmax ->
      fun x -> fst (Nx.top_k ~k:(min 4 c.n) ~axis (Nx.softmax ~axes x))
  | Argmax -> fun x -> Nx.cast dt (Nx.argmax ~axis ~keepdims:true x)
  | Sum_dot ->
      fun x ->
        Nx.sum ~axes ~keepdims:true (Nx.mul x (Nx.sum ~axes ~keepdims:true x))
  | Cumsum -> fun x -> Nx.cumsum ~axis (Nx.softmax ~axes x)
  | Col_divide ->
      fun x -> Nx.div x (Nx.sum ~axes:[ 1 - axis ] ~keepdims:true (Nx.abs x))
  | Gathered ->
      let reversed = Array.init c.n (fun i -> Int64.of_int (c.n - 1 - i)) in
      let at = Nx.place on (Nx.create Nx.int64 [| c.n |] reversed) in
      fun x -> Nx.softmax ~axes (Nx.take ~axis at x)

let input c =
  let st = Random.State.make [| c.seed |] in
  let normal () =
    let u = 1. -. Random.State.float st 1. and v = Random.State.float st 1. in
    3. *. sqrt (-2. *. log u) *. cos (2. *. Float.pi *. v)
  in
  let xs = Array.init (c.rows * c.n) (fun _ -> normal ()) in
  (* The element [i] of row [r]. *)
  let at r i = if c.first then (i * c.rows) + r else (r * c.n) + i in
  if c.specials then
    List.iteri
      (fun r v -> if r < c.rows then xs.(at r (min 1 (c.n - 1))) <- v)
      [ Float.nan; Float.infinity; -0. ];
  let shape = if c.first then [| c.n; c.rows |] else [| c.rows; c.n |] in
  Nx.create Nx.float32 shape xs

let tolerance (F dt) =
  if Nx.Dtype.equal dt Nx.float64 then 1e-12
  else if Nx.Dtype.equal dt Nx.float16 then 2e-3
  else if Nx.Dtype.equal dt Nx.bfloat16 then 1e-2
  else 1e-6

(* The roundings a term of a float sum of [n] terms passes in blocks, as
   Nx_kernel's bounds count them: [β(n)]. *)
let beta n = (((5 * min n 256) + 3) / 4) + ((n + 127) / 128)

(* Twice the bound of the sums a program reads, once a side, relative to the
   largest magnitude: a sum of [t] terms, a row's or a column's, within
   [γ(β(t)) Σ|x|] (rune.mli, Reductions), and Cumsum's running sum over a
   softmax, whose positive terms sum to the largest magnitude, [γ(n - 1)]
   more. Sums of floats narrower than float32 accumulate in float32. *)
let summed c =
  let (F dt) = c.dtype in
  let u = if Nx.Dtype.equal dt Nx.float64 then 0x1p-53 else 0x1p-24 in
  let t = if c.program = Col_divide then c.rows else c.n in
  let roundings = beta t + if c.program = Cumsum then c.n - 1 else 0 in
  2. *. float_of_int roundings *. u

let law (module S : Nx.Devices) c =
  let (F dt) = c.dtype in
  let x = Nx.cast dt (input c) in
  let eager = apply c dt Nx.Host.on x in
  let compiled = Rune.jit' (apply c dt S.on) (Nx.place S.on x) in
  let values y = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on y)) in
  let want = values eager and got = values compiled in
  let finite = Array.to_list want |> List.filter Float.is_finite in
  let scale = List.fold_left (fun m v -> Float.max m (Float.abs v)) 0. finite in
  let tol =
    if c.program = Argmax then 0.
    else (tolerance c.dtype +. summed c) *. scale
  in
  let misses =
    List.filter_map
      (fun i ->
        let w = want.(i) and g = got.(i) in
        let ok =
          if Float.is_nan w then Float.is_nan g
          else if Float.is_finite w then Float.abs (g -. w) <= tol
          else g = w
        in
        if ok then None else Some (Printf.sprintf "%d: %h, not %h" i g w))
      (List.init (Array.length want) Fun.id)
  in
  equal
    ~msg:(Format.asprintf "%a" pp c)
    (list string) []
    (List.filteri (fun i _ -> i < 8) misses)
