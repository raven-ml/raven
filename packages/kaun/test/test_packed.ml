(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Layers over packed matrices ([Nx_quant.matrix]): a layer reads one where it
   reads a float matrix, and a transformation takes it by its bytes. *)

open Windtrap
open Kaun
module T = Nx.Ptree

type fdt = F : (float, 'b) Nx.dtype -> fdt

let fdts = Nx.[ F float32; F bfloat16; F float16; F float64 ]
let fdt = Gen.of_list ~pp:(fun ppf (F d) -> Nx.Dtype.pp ppf d) fdts

type format = Mxfp4 | Mxfp4_blocks | Q8_0 | Q4_K | Q6_K | Iq4_nl

let formats = [ Mxfp4; Mxfp4_blocks; Q8_0; Q4_K; Q6_K; Iq4_nl ]

let format_name = function
  | Mxfp4 -> "mxfp4"
  | Mxfp4_blocks -> "mxfp4_blocks"
  | Q8_0 -> "q8_0"
  | Q4_K -> "q4_k"
  | Q6_K -> "q6_k"
  | Iq4_nl -> "iq4_nl"

let format =
  Gen.of_list
    ~pp:(fun ppf f -> Format.pp_print_string ppf (format_name f))
    formats

(* The name a refusal gives a format. *)
let stored_name = function
  | Mxfp4 | Mxfp4_blocks -> "MXFP4"
  | Q8_0 -> "Q8_0"
  | Q4_K -> "Q4_K"
  | Q6_K -> "Q6_K"
  | Iq4_nl -> "IQ4_NL"

(* A block's values, its bytes, and the offsets of its float16 scales. *)
let layout = function
  | Mxfp4 -> (32, 17, [])
  | Mxfp4_blocks -> (32, 17, [])
  | Q8_0 -> (32, 34, [ 0 ])
  | Q4_K -> (256, 144, [ 0; 2 ])
  | Q6_K -> (256, 210, [ 208 ])
  | Iq4_nl -> (32, 18, [ 0 ])

(* The weight of [n] rows of [blocks] blocks that the bytes [b] hold, [n *
   blocks] blocks of [format]. Its scales are made finite: an MXFP4 exponent
   from -7 to 7, a float16 scale of magnitude from 0.5 to 2. *)
let weight format ~n ~blocks b : Nx.host Nx_quant.t =
  let _, bytes, halves = layout format in
  let b = Array.copy b in
  let count = n * blocks in
  let u8 shape a = Nx.create Nx.uint8 shape a in
  let exponent v = 120 + (v mod 15) in
  for i = 0 to count - 1 do
    List.iter
      (fun at ->
        let high = b.((i * bytes) + at + 1) in
        b.((i * bytes) + at + 1) <- high land 0x80 lor (0x38 + (high land 7)))
      halves
  done;
  match format with
  | Mxfp4 ->
      let codes = Array.sub b 0 (count * 16) in
      let scales = Array.init count (fun i -> exponent b.((count * 16) + i)) in
      Nx_quant.mxfp4
        ~scales:(u8 [| n; blocks |] scales)
        (u8 [| n; blocks * 16 |] codes)
  | Mxfp4_blocks ->
      for i = 0 to count - 1 do
        b.(i * bytes) <- exponent b.(i * bytes)
      done;
      Nx_quant.mxfp4_blocks (u8 [| n; blocks * bytes |] b)
  | Q8_0 -> Nx_quant.q8_0 (u8 [| n; blocks * bytes |] b)
  | Q4_K -> Nx_quant.q4_k (u8 [| n; blocks * bytes |] b)
  | Q6_K -> Nx_quant.q6_k (u8 [| n; blocks * bytes |] b)
  | Iq4_nl -> Nx_quant.iq4_nl (u8 [| n; blocks * bytes |] b)

(* A weight of [n] outputs under its format's name. *)
let weights ?(n = Gen.int_range 0 3) ?(blocks = Gen.int_range 0 2) () =
  let open Gen in
  let* f = format in
  let* n = n in
  let* blocks = blocks in
  let _, bytes, _ = layout f in
  let+ b = array ~size:(constant (n * blocks * bytes)) (int_range 0 255) in
  (f, weight f ~n ~blocks b)

let dims w =
  let s = Nx_quant.shape w in
  (s.(0), s.(1))

(* A value's shape and its elements' bits, every NaN alike: its sign and payload
   are a kernel's own. Float64 holds each narrower float exactly. *)
let value = pair (array int) (array int64)

let value_of t =
  let bits v = if Float.is_nan v then 0L else Int64.bits_of_float v in
  (Nx.shape t, Array.map bits (Nx.to_array (Nx.cast Nx.float64 t)))

let entry =
  Gen.frequency
    [
      (30, Gen.float_range (-1.) 1.);
      ( 1,
        Gen.of_list ~pp:Format.pp_print_float
          [ Float.nan; Float.infinity; Float.neg_infinity; -0. ] );
    ]

type view = Contiguous | Broadcast | Flipped

(* An input at each float dtype. *)
type input = { at : 'b. (float, 'b) Nx.dtype -> (float, 'b, Nx.host) Nx.t }

(* An input of [k] elements behind a batch of up to two axes, each from no
   element to three, contiguous or a view. *)
let input k =
  let open Gen in
  let* batch = list ~size:(int_range 0 2) (int_range 0 3) in
  let shape = Array.of_list (batch @ [ k ]) in
  let+ xs = array ~size:(constant (Array.fold_left ( * ) 1 shape)) entry
  and+ view = of_list [ Contiguous; Broadcast; Flipped ] in
  let at (type b) (dt : (float, b) Nx.dtype) : (float, b, Nx.host) Nx.t =
    let x = Nx.cast dt (Nx.create Nx.float64 shape xs) in
    match view with
    | Broadcast when Array.length shape >= 2 && shape.(0) > 0 ->
        Nx.broadcast_to shape (Nx.slice [ Nx.R (0, 1) ] x)
    | Flipped -> Nx.flip x
    | Contiguous | Broadcast -> x
  in
  { at }

let linears =
  let open Gen in
  with_pp
    (fun ppf ((f, w), F dt, _, bias, sum) ->
      let n, k = dims w in
      Format.fprintf ppf "%s [%d; %d] at %a, bias %b, sum %b" (format_name f) n
        k Nx.Dtype.pp dt bias sum)
    (let* ((_, w) as fw) = weights () in
     let+ dt = fdt
     and+ x = input (snd (dims w))
     and+ bias = bool
     and+ sum = bool in
     (fw, dt, x, bias, sum))

let law_linear ((f, w), F dt, x, bias, sum) =
  let n, k = dims w in
  List.iter (fun g -> cover ("a " ^ format_name g ^ " weight") (f = g)) formats;
  cover "no output" (n = 0);
  cover "no input" (k = 0);
  cover "a bias" bias;
  cover "keeping its sum" sum;
  let x = x.at dt in
  cover "no row" (Nx.numel x = 0 && k > 0);
  let b =
    if bias then
      Some (Nx.cast dt (Nx.arange_f Nx.float64 0. (float_of_int n) 1.))
    else None
  in
  let p = { Linear.w = Nx_quant.matrix dt w; b } in
  equal value
    (value_of (Nx_quant.apply ~sum ?init:b w x))
    (value_of (Linear.apply ~sum p x))

let embeddings =
  let open Gen in
  with_pp
    (fun ppf ((f, w), F dt, ids) ->
      let n, k = dims w in
      Format.fprintf ppf "%s [%d; %d] at %a, ids %a" (format_name f) n k
        Nx.Dtype.pp dt Nx.pp ids)
    (let* ((_, w) as fw) = weights ~n:(int_range 1 4) () in
     let n = fst (dims w) in
     let* shape = list ~size:(int_range 0 2) (int_range 0 3) in
     let shape = Array.of_list shape in
     let id =
       frequency
         [
           (6, int_range 0 (n - 1));
           (1, of_list ~pp:Format.pp_print_int [ -1; n; min_int; max_int ]);
         ]
     in
     let+ dt = fdt
     and+ ids = array ~size:(constant (Array.fold_left ( * ) 1 shape)) id in
     (fw, dt, Nx.create Nx.int64 shape (Array.map Int64.of_int ids)))

let law_embedding ((f, w), F dt, ids) =
  let n, _ = dims w in
  List.iter (fun g -> cover ("a " ^ format_name g ^ " weight") (f = g)) formats;
  cover "no id" (Nx.numel ids = 0);
  cover "an id of no axis" (Nx.ndim ids = 0);
  cover "an id out of range"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int n) (Nx.to_array ids));
  let m = Nx_quant.matrix dt w in
  let rows = value_of (Nx_quant.dequant dt (Nx_quant.take ~axis:0 ids w)) in
  equal ~msg:"Embedding.apply" value rows
    (value_of (Embedding.apply { Embedding.table = m } ids));
  equal ~msg:"Nx.take" value rows (value_of (Nx.take ~axis:0 ids m))

(* Transformations *)

let linear () = T.instantiate (module Linear)
let f32 = Nx.float32

(* A fixed weight of [format], three outputs of one block of inputs, whose byte
   [i] is [seed + 37 i] modulo 256. *)
let fixed ?(seed = 11) format =
  let _, bytes, _ = layout format in
  weight format ~n:3 ~blocks:1
    (Array.init (3 * bytes) (fun i -> (seed + (37 * i)) land 255))

let inputs_of w = snd (dims w)

let ramp shape =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create f32 shape
    (Array.init n (fun i -> float_of_int ((i * 7 mod 13) - 6) /. 8.))

let floats t = Nx.to_array (Nx.cast Nx.float64 t)

(* Bounds

   Two results of one float32 contraction, its products summed in orders that
   differ, as eagerly and compiled, or by the packed and the decoded matrix,
   differ by at most twice the bound [Nx.contract] states for each: of [k]
   products per output it is within [u |r| + (1 + u) γ(β(k)) Σ|a||b|] of the
   exact [r = init + Σ a b], [u = 2^-24], [γ(n) = n u / (1 - n u)] and [β(k) =
   ⌈5 min(k, 256) / 4⌉ + ⌈k / 128⌉] (Nx_kernel's error bounds), and [|r| <=
   |init| + Σ|a||b|]. Its accumulator is float32, as its result, so no rounding
   follows. The bounds are computed at float64, from the decoded matrix [m], [[|
   n; k |]], and [|init|], [[| n |]]. *)

let u = Float.ldexp 1. (-24)

let gamma n =
  let v = Float.of_int n *. u in
  v /. (1. -. v)

let beta k = (((5 * min k 256) + 3) / 4) + ((k + 127) / 128)
let f64 = Nx.float64

(* Each output's bound, of rows [x], [[| …; k |]]. *)
let product_bound m init x =
  let k = Nx.dim (-1) m in
  let s = Nx.matmul (Nx.abs (Nx.cast f64 x)) (Nx.matrix_transpose (Nx.abs m)) in
  let r = Nx.add s (Nx.abs init) in
  Nx.add (Nx.mul_s r u) (Nx.mul_s s ((1. +. u) *. gamma (beta k)))

(* [a] and [b] differ at each element by at most [bound]'s. *)
let within ~msg bound a b =
  let bound = Nx.to_array bound in
  Array.iteri
    (fun i t ->
      at_most
        ~msg:(Printf.sprintf "%s, element %d" msg i)
        float_exact ~than:t
        (Float.abs (a.(i) -. b.(i))))
    bound

(* Two results of one product of rows [x] by [m] from [init]. *)
let products ~msg m init x a b =
  within ~msg (Nx.mul_s (product_bound m init x) 2.) a b

(* A compiled read of the matrix is the compiled [Nx_quant.apply] of its weight,
   bit for bit, and the eager read to the tolerance of the order a compiled sum
   takes. *)
let test_jit format =
  Compiled.here ();
  let w = fixed format and w' = fixed ~seed:91 format in
  let x = ramp [| 2; inputs_of w |] in
  let b = ramp [| 3 |] in
  let p w = { Linear.w = Nx_quant.matrix f32 w; b = Some b } in
  let read p x = Linear.apply p x in
  let direct w x = Nx_quant.apply ~init:b w x in
  let compiled = Rune.jit T.(linear () @-> tensor @-> returns tensor) read in
  let reference =
    Rune.jit T.(v Nx_quant.walk @-> tensor @-> returns tensor) direct
  in
  let y = compiled (p w) x and y' = compiled (p w') x in
  let eager ~msg w y =
    products ~msg (Nx_quant.dequant f64 w) (Nx.cast f64 b) x
      (floats (read (p w) x))
      (floats y)
  in
  equal ~msg:"an argument" value (value_of (reference w x)) (value_of y);
  eager ~msg:"an argument, and eager" w y;
  equal ~msg:"other bytes through the same function" value
    (value_of (reference w' x))
    (value_of y');
  eager ~msg:"other bytes, and eager" w' y';
  let captured = Rune.jit' (read (p w)) x in
  equal ~msg:"a capture" value
    (value_of (Rune.jit' (direct w) x))
    (value_of captured);
  eager ~msg:"a capture, and eager" w captured

(* The bytes of a weight's parts, in walk order. *)
let bytes w =
  Array.concat
    (List.rev
       (T.fold (T.v Nx_quant.walk)
          (fun _ t acc -> Nx.to_array (Nx.cast Nx.float64 t) :: acc)
          w []))

let packed ~msg m =
  match Nx_quant.find m with
  | Some w -> bytes w
  | None -> failf "%s: no packed matrix" msg

(* The gradient of [Σ y²] in [x], [y] the rows [x] by [m] from [init], is [2 y
   m], a product of [n] terms per input. Each [y] is within [e], the product's
   bound, of the exact one, so two differ by [2 e] and each is at most [|init| +
   Σ|x||m| + e]: two gradients differ by at most [(4 e + 4 (1 + u) γ(β(n))
   |y|max) |m|], the first term the difference of their [2 y] carried through
   [m], the second each product's own bound. *)
let gradient_bound m init x =
  let n = Nx.dim 0 m in
  let e = product_bound m init x in
  let s = Nx.matmul (Nx.abs (Nx.cast f64 x)) (Nx.matrix_transpose (Nx.abs m)) in
  let most = Nx.add (Nx.add s (Nx.abs init)) e in
  let c =
    Nx.add (Nx.mul_s e 4.) (Nx.mul_s most (4. *. (1. +. u) *. gamma (beta n)))
  in
  Nx.matmul c (Nx.abs m)

let test_grad format =
  let w = fixed format in
  let x = ramp [| 2; inputs_of w |] in
  let b = Some (ramp [| 3 |]) in
  let p = { Linear.w = Nx_quant.matrix f32 w; b } in
  let p0 = { Linear.w = Nx_quant.dequant f32 w; b } in
  let loss p x = Nx.sum (Nx.square (Linear.apply p x)) in
  within ~msg:"in x"
    (gradient_bound (Nx_quant.dequant f64 w) (Nx.cast f64 (Option.get b)) x)
    (floats (Rune.grad' (loss p0) x))
    (floats (Rune.grad' (loss p) x));
  (* The matrix's derivative is its parts': bytes, whose gradient is zero. *)
  let g = Rune.grad (linear ()) (fun p -> loss p x) p in
  equal ~msg:"in the matrix" (array float_exact)
    (Array.make (Array.length (bytes w)) 0.)
    (packed ~msg:"the gradient at the matrix" g.Linear.w)

let test_vmap format =
  let w = fixed format in
  let k = inputs_of w in
  let xs = ramp [| 4; 2; k |] in
  let b = ramp [| 3 |] in
  let p = { Linear.w = Nx_quant.matrix f32 w; b = Some b } in
  let lanes =
    Nx.stack ~axis:0
      (List.init 4 (fun i -> Linear.apply p (Nx.slice [ Nx.I i ] xs)))
  in
  products ~msg:"each lane" (Nx_quant.dequant f64 w) (Nx.cast f64 b) xs
    (floats lanes)
    (floats (Rune.vmap' (Linear.apply p) xs))

(* Adapters over a packed matrix: LoRA reads the model's matrix through
   [Linear.apply], which reads a packed one. *)

let adapters () = T.(nest (module Linear) (option (instantiate (module Lora))))

let test_lora format =
  let w = fixed format in
  let x = ramp [| 2; inputs_of w |] in
  let model = { Linear.w = Nx_quant.matrix f32 w; b = None } in
  let scale = Lora.Alpha 4. in
  let ads =
    Lora.init (module Linear) ~key:(Nx.Rng.key 7) ~ranks:(fun _ -> Some 2) model
  in
  (* [b] starts at zero, where [a] has no gradient. *)
  let nonzero l = { l with Lora.b = Nx.add_s l.Lora.b 0.25 } in
  let ads = { ads with Linear.w = Option.map nonzero ads.Linear.w } in
  let adapted a = Lora.adapted (module Linear) ~scale model a in
  let l = Option.get ads.Linear.w in
  equal ~msg:"the packed read and the adapter's term" value
    (value_of
       (Nx.add (Linear.apply model x) (Nx.cast f32 (Lora.apply ~scale l x))))
    (value_of (Linear.apply (adapted ads) x));
  let loss a = Nx.sum (Nx.square (Linear.apply (adapted a) x)) in
  let g = Option.get (Rune.grad (adapters ()) loss ads).Linear.w in
  let moves t = Array.exists (fun v -> v <> 0.) (floats t) in
  equal ~msg:"a's gradient is not zero" bool true (moves g.Lora.a);
  equal ~msg:"b's gradient is not zero" bool true (moves g.Lora.b);
  (* A merged matrix is an array of the model's dtype, which the bytes are
     not. *)
  let refusal =
    Printf.sprintf
      ": a packed matrix (%s) is read by products over its inputs and Nx.take \
       along another axis; decode it with Nx_quant.dequant"
      (stored_name format)
  in
  raises_match ~msg:"Lora.merged"
    (function
      | Invalid_argument m -> String.ends_with ~suffix:refusal m | _ -> false)
    (fun () -> Lora.merged (module Linear) (adapted ads))

let test_step format =
  let w = fixed format in
  let x = ramp [| 2; inputs_of w |] in
  let p = { Linear.w = Nx_quant.matrix f32 w; b = Some (ramp [| 3 |]) } in
  let loss p = Nx.sum (Nx.square (Linear.apply p x)) in
  let s = linear () in
  let grads = Rune.grad s loss p in
  let p', _ =
    Vega.sgd_step s ~lr:(Vega.rate 0.5) (Vega.sgd_init s p) ~params:p ~grads
  in
  equal ~msg:"the matrix" (array float_exact) (bytes w)
    (packed ~msg:"the step's matrix" p'.Linear.w);
  equal ~msg:"the bias moves" bool true
    (floats (Option.get p.Linear.b) <> floats (Option.get p'.Linear.b))

(* A model that holds a matrix's exchange: an optimizer and a save refuse it
   before they make anything of it, where each would allocate arrays of its
   decoded size. *)
let test_exchange format =
  let w = fixed format in
  let p =
    {
      Linear.w = Nx.matrix_transpose (Nx_quant.matrix f32 w);
      b = Some (ramp [| inputs_of w |]);
    }
  in
  (* The function of a structure that reaches the matrix's exchange first names
     itself. *)
  let refused = function
    | Invalid_argument m ->
        String.starts_with ~prefix:"Nx.Ptree." m
        && String.ends_with
             ~suffix:
               (Printf.sprintf
                  ": w: a packed matrix (%s) is read by products over its \
                   inputs and Nx.take along another axis; decode it with \
                   Nx_quant.dequant"
                  (stored_name format))
             m
    | _ -> false
  in
  raises_match ~msg:"Vega.adam_init" refused (fun () ->
      Vega.adam_init (linear ()) p);
  raises_match ~msg:"Nx_io.Archive.of_value" refused (fun () ->
      Nx_io.Archive.of_value (linear ()) p)

let () =
  let by_format name f = cases name ~id:format_name formats f in
  exit
    (run "kaun packed"
       [
         group "Linear.apply"
           [
             prop ~count:300
               "of a packed matrix is Nx_quant.apply from its bias, bit for bit"
               linears law_linear;
           ];
         group "Embedding.apply"
           [
             prop ~count:300
               "of a packed table, and Nx.take, are dequant of Nx_quant.take, \
                bit for bit"
               embeddings law_embedding;
           ];
         group "transformations"
           [
             by_format
               "Rune.jit of a read is Rune.jit of Nx_quant.apply, the matrix \
                an argument, other bytes, and a capture"
               test_jit;
             by_format
               "Rune.grad in x is the decoded matrix's, and zero bytes in the \
                matrix"
               test_grad;
             by_format "Rune.vmap equals the stack of its lanes" test_vmap;
           ];
         group "Vega" [ by_format "a step keeps the matrix's bytes" test_step ];
         group "exchange"
           [
             by_format
               "a model that holds a matrix's exchange is refused by an \
                optimizer and a save"
               test_exchange;
           ];
         group "Lora"
           [
             by_format
               "an adapted packed matrix reads as the packed read and the \
                adapter's term, its adapters have a gradient, and it has no \
                merged matrix"
               test_lora;
           ];
       ])
