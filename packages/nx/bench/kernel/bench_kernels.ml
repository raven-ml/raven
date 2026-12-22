(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernel libraries' rows, each through Nx_kernel.S and named
   <backend>/<op>-<case>: the same rows for every backend, its copies and casts,
   a copy of one element and the cost of a call among them. nx.cpu runs at the
   target table it starts with. *)

module A = Nx_array
module D = Nx_array.Dtype
module M = Nx_array.Move

let strf = Printf.sprintf
let row name setup f = Thumper.bench_with_setup ~setup name f

let ok = function
  | A.Done -> ()
  | _ -> failwith "the kernels refused a bench operand"

(* A call of [map] on the one node [n] over [loads], read plain, into
   [dst]: the program and the arrays built once, as a caller holds them. *)
let one ins n dst loads : _ * A.any iarray * Nx_kernel.load iarray =
  ( Nx_kernel.Prog.of_node ~ins:(Iarray.of_array ins) n,
    [| A.Any dst |],
    Iarray.map (fun (A.Any x) -> Nx_kernel.Plain x) (Iarray.of_array loads) )

let call (module K : Nx_kernel.S) (p, dsts, loads) = ok (K.map p ~dsts loads)

(* [src] cast into [dst] by nx.cpu. *)
let cast_into ~dst src =
  let s = D.Any (A.dtype src) and d = D.Any (A.dtype dst) in
  call (module Nx_cpu) (one [| s |] (Op1 (Cast, d, 0)) dst [| A.Any src |])

let kib = 1024
let mib = 1024 * kib

let count n =
  if n mod mib = 0 then strf "%dM" (n / mib)
  else if n mod kib = 0 then strf "%dK" (n / kib)
  else string_of_int n

(* The element counts of the size classes: 4 KiB, 256 KiB, 4 MiB and 64 MiB of
   float32, from L1 to memory. *)
let sizes = [ kib; 64 * kib; mib; 16 * mib ]

let short (type v s) (dt : (v, s) D.t) =
  match dt with
  | D.Float64 -> "f64"
  | D.Float32 -> "f32"
  | D.Float16 -> "f16"
  | D.Bfloat16 -> "bf16"
  | D.Float8_e4m3fn -> "e4m3"
  | D.Float8_e5m2 -> "e5m2"
  | D.Float4_e2m1fn -> "e2m1"
  | D.Int64 -> "i64"
  | D.Uint64 -> "u64"
  | D.Int32 -> "i32"
  | D.Uint32 -> "u32"
  | D.Int16 -> "i16"
  | D.Uint16 -> "u16"
  | D.Int8 -> "i8"
  | D.Uint8 -> "u8"
  | D.Int4 -> "i4"
  | D.Uint4 -> "u4"
  | D.Complex128 -> "c128"
  | D.Complex64 -> "c64"
  | D.Bool -> "bool"
  | D.Bit -> "bit"

(* Arrays of shape [s] whose element [i] in C order is [x i], written through
   a Bigarray: Array.init holds every element in OCaml's heap, an int64 boxed,
   which cost a row of 16 Mi elements 0.4 s of setup. [float64s]'s array lies
   over the Bigarray, a source to cast from; [int64s] copies into an array of
   the host's, as a row's operands are. *)
let float64s s x =
  let n = Array.fold_left ( * ) 1 s in
  let b = Bigarray.Array1.create Bigarray.float64 Bigarray.c_layout n in
  for i = 0 to n - 1 do
    Bigarray.Array1.unsafe_set b i (x i)
  done;
  A.of_bigarray D.Float64 (Bigarray.reshape (Bigarray.genarray_of_array1 b) s)

let int64s s x =
  let n = Array.fold_left ( * ) 1 s in
  let b = Bigarray.Array1.create Bigarray.int64 Bigarray.c_layout n in
  for i = 0 to n - 1 do
    Bigarray.Array1.unsafe_set b i (x i)
  done;
  let src = Bigarray.reshape (Bigarray.genarray_of_array1 b) s in
  let a = A.create Rig.host D.Int64 (Iarray.of_array s) in
  A.transfer ~src:(A.of_bigarray D.Int64 src) ~dst:a;
  a

(* An array of [dt] and shape [s] holding stores of 251 values in [-46.25,
   46.25], as data a kernel meets. *)
let filled (type v s) (dt : (v, s) D.t) s : (v, s) A.t =
  let x i = float_of_int ((i * 7919 mod 251) - 125) *. 0.37 in
  let src = float64s s x in
  let a = A.create Rig.host dt (Iarray.of_array s) in
  cast_into ~dst:a src;
  a

(* A copy of [a ()]. *)
let copy name a (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let a = a () in
      let d = D.Any (A.dtype a) in
      let dst = A.create Rig.host (A.dtype a) (A.Layout.shape (A.layout a)) in
      one [| d |] (Op1 (Copy, d, 0)) dst [| A.Any a |])
    (call (module K))

(* A cast of [n] elements of [s] into [d]. *)
let cast (type v s w r) (s : (v, s) D.t) (d : (w, r) D.t) n
    (module K : Nx_kernel.S) =
  row
    (strf "cast-%s-%s-%s" (short s) (short d) (count n))
    (fun () ->
      one [| D.Any s |]
        (Op1 (Cast, D.Any d, 0))
        (A.create Rig.host d [| n |])
        [| A.Any (filled s [| n |]) |])
    (call (module K))

(* A cast of the transpose of [n × n] elements of [s] into [d]: a narrow
   float's strided elements go through the stage's buffer. *)
let transposed_cast (type v s w r) (s : (v, s) D.t) (d : (w, r) D.t) n
    (module K : Nx_kernel.S) =
  row
    (strf "cast-%s-%s-%dx%d-transposed" (short s) (short d) n n)
    (fun () ->
      let a =
        Option.get (A.move (M.Permute [| 1; 0 |]) (filled s [| n; n |]))
      in
      one [| D.Any s |]
        (Op1 (Cast, D.Any d, 0))
        (A.create Rig.host d [| n; n |])
        [| A.Any a |])
    (call (module K))

let f32 = D.Float32

let copy_rows =
  [ copy "copy-f32-1" (fun () -> filled f32 [| 1 |]) ]
  @ List.map
      (fun n -> copy ("copy-f32-" ^ count n) (fun () -> filled f32 [| n |]))
      sizes
  @ [
      copy "copy-transposed-512x512" (fun () ->
          Option.get (A.move (M.Permute [| 1; 0 |]) (filled f32 [| 512; 512 |])));
      copy "copy-transposed-4096x4096" (fun () ->
          Option.get
            (A.move (M.Permute [| 1; 0 |]) (filled f32 [| 4096; 4096 |])));
      (* Past the M1 Max's 48 MiB system cache and TLB reach, as 4096x4096 is,
         with rows that are no power of two apart. *)
      copy "copy-transposed-4000x4000" (fun () ->
          Option.get
            (A.move (M.Permute [| 1; 0 |]) (filled f32 [| 4000; 4000 |])));
      (* float64's square blocks, 32 MiB: past fudge's and nonnormal's
         largest caches. *)
      copy "copy-transposed-f64-2048x2048" (fun () ->
          Option.get
            (A.move (M.Permute [| 1; 0 |]) (filled D.Float64 [| 2048; 2048 |])));
      (* A row broadcast over rows. *)
      copy "copy-broadcast-1024x1024-1024" (fun () ->
          Option.get
            (A.move (M.Broadcast [| 1024; 1024 |]) (filled f32 [| 1024 |])));
      (* The 2x2 windows of a pooling layer, the column window's axis before the
         row window's. *)
      copy "copy-2x2-windows-32x16x26x26" (fun () ->
          let a = filled f32 [| 32; 16; 26; 26 |] in
          let w axis = { M.axis; size = 2; step = 2; dilation = 1 } in
          let v = Option.get (A.move (M.Window [| w 2; w 3 |]) a) in
          Option.get (A.move (M.Permute [| 0; 1; 2; 3; 5; 4 |]) v));
      copy "copy-i4-1M" (fun () -> filled D.Int4 [| mib |]);
    ]

(* float32 to float16 and to int32 at every size, then one cast per class of
   pairs at 1 Mi elements: narrow floats encoded and decoded, floats to integers
   and back, widening and narrowing, a double to a narrow float, 64-bit integers
   to floats, sub-byte unpacking and packing, complex and boolean. *)
let cast_rows =
  let m = mib in
  List.concat_map (fun n -> [ cast f32 D.Float16 n; cast f32 D.Int32 n ]) sizes
  @ [
      cast D.Float16 f32 m;
      cast f32 D.Bfloat16 m;
      cast D.Bfloat16 f32 m;
      transposed_cast D.Bfloat16 f32 1024;
      transposed_cast D.Float8_e4m3fn f32 1024;
      cast f32 D.Float8_e4m3fn m;
      cast D.Float8_e4m3fn f32 m;
      cast D.Int32 f32 m;
      cast f32 D.Int8 m;
      cast f32 D.Uint8 m;
      cast D.Int8 f32 m;
      cast D.Int64 f32 m;
      cast D.Uint64 f32 m;
      cast f32 D.Float64 m;
      cast D.Float64 f32 m;
      cast D.Float64 D.Float16 m;
      cast D.Int32 D.Int64 m;
      cast D.Int64 D.Int32 m;
      cast D.Int4 D.Int8 m;
      cast D.Int8 D.Int4 m;
      cast D.Complex64 D.Complex128 m;
      cast f32 D.Bool m;
      cast D.Bool f32 m;
    ]

(* One-node maps into a fresh C-contiguous array, the call built by
   [setup]. *)
let apply name setup (module K : Nx_kernel.S) = row name setup (call (module K))

let fill n =
  let f = D.Any f32 in
  apply
    ("fill-f32-" ^ count n)
    (fun () ->
      one [||]
        (Const (f, Nx_kernel.Prog.bits f32 1.5))
        (A.create Rig.host f32 [| n |])
        [||])

let binary name k dt n rd =
  apply name (fun () ->
      one [| D.Any dt; D.Any dt |]
        (Op2 (k, 0, 1))
        (A.create Rig.host rd [| n |])
        [| A.Any (filled dt [| n |]); A.Any (filled dt [| n |]) |])

(* An add of [n] elements of a narrow dtype. *)
let narrow name dt n =
  apply name (fun () ->
      one [| D.Any dt; D.Any dt |]
        (Op2 (Binary Add, 0, 1))
        (A.create Rig.host dt [| n |])
        [| A.Any (filled dt [| n |]); A.Any (filled dt [| n |]) |])

let narrow_fma name dt n =
  apply name (fun () ->
      one [| D.Any dt; D.Any dt; D.Any dt |]
        (Op3 (Fma, 0, 1, 2))
        (A.create Rig.host dt [| n |])
        (Array.init 3 (fun _ -> A.Any (filled dt [| n |]))))

(* An array of [dt] and shape [s] drawn from N(0, 1), as activations are:
   Box-Muller over a fixed sequence. *)
let normal (type v s) (dt : (v, s) D.t) s : (v, s) A.t =
  let u i = (float_of_int ((i * 7919 mod 65521) + 1)) /. 65522. in
  let x i =
    let r = sqrt (-2. *. log (u (2 * i))) in
    r *. cos (2. *. Float.pi *. u ((2 * i) + 1))
  in
  let src = float64s s x in
  let a = A.create Rig.host dt (Iarray.of_array s) in
  cast_into ~dst:a src;
  a

(* A kind of one operand over [n] elements of [dt]: [filled]'s, or with
   [`Normal] [normal]'s, the row's name then ending in -normal. *)
let unary ?(values = `Filled) name u dt n =
  let x () =
    match values with
    | `Filled -> filled dt [| n |]
    | `Normal -> normal dt [| n |]
  in
  let suffix = match values with `Filled -> "" | `Normal -> "-normal" in
  apply
    (strf "%s-%s-%s%s" name (short dt) (count n) suffix)
    (fun () ->
      one [| D.Any dt |]
        (Op1 (Unary u, D.Any dt, 0))
        (A.create Rig.host dt [| n |])
        [| A.Any (x ()) |])

let apply_rows =
  let m = mib in
  [
    fill 1;
    fill m;
    apply "iota-i64-1M" (fun () ->
        one [||] (Coord 0) (A.create Rig.host D.Int64 [| m |]) [||]);
  ]
  @ List.map
      (fun n -> binary ("add-f32-" ^ count n) (Binary Add) f32 n f32)
      [ 1; kib; m ]
  @ [
      apply "add-f32-1M-transposed" (fun () ->
          let x = filled f32 [| 1024; 1024 |] in
          one [| D.Any f32; D.Any f32 |]
            (Op2 (Binary Add, 0, 1))
            (A.create Rig.host f32 [| 1024; 1024 |])
            [|
              A.Any (Option.get (A.move (M.Permute [| 1; 0 |]) x));
              A.Any (filled f32 [| 1024; 1024 |]);
            |]);
      binary "add-i8-1M" (Binary Add) D.Int8 m D.Int8;
      (* Narrow dtypes through their carriers. *)
      narrow "add-bf16-1M" D.Bfloat16 m;
      narrow "add-e4m3-1M" D.Float8_e4m3fn m;
      narrow "add-i4-1M" D.Int4 m;
      binary "less-f32-1M" (Compare Less) f32 m D.Bool;
      binary "mul-c64-1M" (Binary Mul) D.Complex64 m D.Complex64;
      binary "mul-c128-1M" (Binary Mul) D.Complex128 m D.Complex128;
      binary "maximum-f32-1M" (Binary Maximum) f32 m f32;
      apply "where-f32-1M" (fun () ->
          let c = A.create Rig.host D.Bool [| m |] in
          let f = D.Any f32 in
          call (module Nx_cpu)
            (one [| f; f |]
               (Op2 (Compare Less, 0, 1))
               c
               [| A.Any (filled f32 [| m |]); A.Any (filled f32 [| m |]) |]);
          one [| D.Any D.Bool; f; f |]
            (Op3 (Where, 0, 1, 2))
            (A.create Rig.host f32 [| m |])
            [| A.Any c; A.Any (filled f32 [| m |]); A.Any (filled f32 [| m |]) |]);
      apply "fma-f32-1M" (fun () ->
          let f = D.Any f32 in
          one [| f; f; f |]
            (Op3 (Fma, 0, 1, 2))
            (A.create Rig.host f32 [| m |])
            (Array.init 3 (fun _ -> A.Any (filled f32 [| m |]))));
      (* A narrow float's fma rounds its exact value once, through float32. *)
      narrow_fma "fma-f16-1M" D.Float16 m;
      narrow_fma "fma-bf16-1M" D.Bfloat16 m;
      (* An operand of one element a row, which decodes once. *)
      apply "add-bf16-1024x1024-column" (fun () ->
          let bf = D.Any D.Bfloat16 and s = [| 1024; 1024 |] in
          let column = filled D.Bfloat16 [| 1024; 1 |] in
          one [| bf; bf |]
            (Op2 (Binary Add, 0, 1))
            (A.create Rig.host D.Bfloat16 (Iarray.of_array s))
            [|
              A.Any (filled D.Bfloat16 s);
              A.Any
                (Option.get
                   (A.move (M.Broadcast (Iarray.of_array s)) column));
            |]);
    ]
  (* A unary kind that moves bits, then the transcendental kinds. *)
  @ [ unary "neg" Neg f32 m ]
  @ List.concat_map
      (fun (name, u) -> [ unary name u f32 m; unary name u D.Float64 m ])
      Nx_kernel.Prog.
        [
          ("exp", Exp); ("log", Log); ("sin", Sin); ("tanh", Tanh); ("erf", Erf);
        ]
  (* erf over its near range most of all, as GELU's activations are. *)
  @ List.map
      (fun (D.Any dt) -> unary ~values:`Normal "erf" Erf dt m)
      [ D.Any f32; D.Any D.Float64 ]

(* Contractions: [a] and [b] laid out by [layout] from C-contiguous arrays of
   the shapes it is given, contracted over [contracting], with
   [init] if given. *)
(* A contraction in [acc] of [operands] into a dst of [out], both [acc]
   by default, from [init] of [out] where given. *)
let contract ?(init = false) ?operands ?out ?(batch : (int * int) iarray = [||])
    ~acc name ~sa ~sb ~layout ~contracting =
  let (D.Any ot) = Option.value operands ~default:acc in
  let (D.Any yt) = Option.value out ~default:acc in
  fun (module K : Nx_kernel.S) ->
    let shape (A.Any x) = Iarray.to_array (A.Layout.shape (A.layout x)) in
    row name
      (fun () ->
        let a, b = layout (A.Any (filled ot sa)) (A.Any (filled ot sb)) in
        let y =
          match
            Nx_kernel.Shape.contract ~batch ~contracting ~segments:None
              (shape a, None) (shape b, None)
          with
          | Ok y -> y
          | Error _ -> failwith "a contraction row's shapes do not fit"
        in
        let init = if init then Some (filled yt y) else None in
        let a : Nx_kernel.operand = { array = a; scale = None } in
        let b : Nx_kernel.operand = { array = b; scale = None } in
        (A.create Rig.host yt (Iarray.of_array y), init, a, b))
      (fun (dst, init, a, b) ->
        ok (K.contract ~batch ~contracting ~segments:None ~acc ~dst ~init a b))

let plain a b = (a, b)

(* [m] float32 rows against an MXFP4 weight: float4 codes stored
   [4096 × 4096] as [n × k], a code of 2^(e - 127) per 32 along k. *)
let mxfp4 name m =
  let acc = D.Any D.Float32 and contracting : _ iarray = [| (1, 1) |] in
  let n = 4096 and k = 4096 in
  fun (module K : Nx_kernel.S) ->
    row name
      (fun () ->
        let codes =
          A.of_array D.Uint8 [| n; k / 32 |]
            (Array.init (n * k / 32) (fun i -> 120 + (i mod 15)))
        in
        let a : Nx_kernel.operand =
          { array = A.Any (filled D.Float32 [| m; k |]); scale = None }
        in
        let b : Nx_kernel.operand =
          { array = A.Any (filled D.Float4_e2m1fn [| n; k |]);
            scale = Some (Exponent codes) }
        in
        (A.create Rig.host D.Float32 [| m; n |], a, b))
      (fun (dst, a, b) ->
        ok
          (K.contract ~batch:[||] ~contracting ~segments:None ~acc ~dst
             ~init:None a b))

(* [t] float32 tokens, each routed to 8 of [g] MXFP4 experts' weights of
   [n × k] stored as [mxfp4]'s: the [8t] rows in token order, each cut
   into its expert's group by Rows segments' ids, as a router gives them.
   Token [i]'s experts are [(5i + 4j) mod g] for [j] below 8, fixed so the
   groups' sizes are. *)
let mxfp4_experts name t g =
  let acc = D.Any D.Float32 and contracting : _ iarray = [| (1, 2) |] in
  let n = 1024 and k = 4096 and m = 8 * t in
  fun (module K : Nx_kernel.S) ->
    row name
      (fun () ->
        let ids =
          Array.init m (fun r ->
              Int64.of_int (((5 * (r / 8)) + (4 * (r mod 8))) mod g))
        in
        let codes =
          A.of_array D.Uint8 [| g; n; k / 32 |]
            (Array.init (g * n * k / 32) (fun i -> 120 + (i mod 15)))
        in
        let a : Nx_kernel.operand =
          { array = A.Any (filled D.Float32 [| m; k |]); scale = None }
        in
        let b : Nx_kernel.operand =
          { array = A.Any (filled D.Float4_e2m1fn [| g; n; k |]);
            scale = Some (Exponent codes) }
        in
        let ids = A.of_array D.Int64 [| m |] ids in
        let segments = Some (Nx_kernel.Rows { ids; a_axis = 0; b_axis = 0 }) in
        (A.create Rig.host D.Float32 [| m; n |], a, b, segments))
      (fun (dst, a, b, segments) ->
        ok
          (K.contract ~batch:[||] ~contracting ~segments ~acc ~dst ~init:None a
             b))

(* The product of [m × k] and [k × n] C-contiguous matrices. *)
let gemm ?init ~acc name m n k =
  contract ?init ~acc name ~sa:[| m; k |] ~sb:[| k; n |] ~layout:plain
    ~contracting:[| (1, 0) |]

let f64 = D.Float64

(* The 100³ float32 product after one by 111 columns of subnormals, whose
   edge sliver of b, packed into a thread's buffer, leaves them where the
   100-column product's edge sliver has its padding. x86 kernels mask
   their loads of b past n; without the masks, each FMA of a subnormal
   takes a microcode assist. The row guards x86 only (on the M1
   it times a plain 100³ product), and only when the worker that packed
   the 111-column edge takes the 100-column edge: always on one thread,
   by chance where threads steal units. Both products sum in chain order. *)
let after_subnormals =
  let acc = D.Any f32 and contracting : _ iarray = [| (1, 0) |] in
  fun (module K : Nx_kernel.S) ->
    let plain a : Nx_kernel.operand = { array = A.Any a; scale = None } in
    let product dst a b =
      ok
        (K.contract ~batch:[||] ~contracting
           ~segments:None ~acc ~dst ~init:None a b)
    in
    row "contract-f32-100-after-subnormals"
      (fun () ->
        let a = filled f32 [| 100; 100 |] in
        let tiny = A.of_array f32 [| 100; 111 |] (Array.make 11100 1e-40) in
        product (A.create Rig.host f32 [| 100; 111 |]) (plain a) (plain tiny);
        ( A.create Rig.host f32 [| 100; 100 |],
          plain a,
          plain (filled f32 [| 100; 100 |]) ))
      (fun (dst, a, b) -> product dst a b)

let contract_rows =
  let acc32 = D.Any f32 and acc64 = D.Any f64 in
  (* Squares of 8 or more: chain order. *)
  let square acc dt n =
    gemm ~acc (Printf.sprintf "contract-%s-%d" dt n) n n n
  in
  (* 8³ is a call's fixed cost: the view, the door, the jobs. *)
  List.map (square acc32 "f32") [ 8; 64; 128; 256; 512; 1024; 2048; 4096 ]
  @ List.map (square acc64 "f64") [ 256; 1024 ]
  @ [
      (* Edge tiles and partial blocks: 40, 50 and 100 are no multiple of
         a tile's side, and their rows lie off 64 bytes. *)
      square acc32 "f32" 40;
      square acc32 "f32" 50;
      square acc32 "f32" 100;
      after_subnormals;
      square acc64 "f64" 40;
      square acc64 "f64" 50;
      square acc64 "f64" 100;
      (* Integers have kernels of their own. *)
      square (D.Any D.Int16) "i16" 256;
      (* Few columns, many rows, [4096 × 256] by [256 × 64]: computed as
         its transpose, whose columns lie apart in dst. *)
      gemm ~acc:acc32 "contract-f32-4096x64x256" 4096 64 256;
      (* A factorisation's update: a triangular solve's half by 32 columns
         of its right-hand sides. *)
      gemm ~acc:acc64 "contract-f64-512x32x512" 512 32 512;
      gemm ~init:true ~acc:acc32 "contract-f32-1024-init" 1024
        1024 1024;
      (* a transposed: the [k × m] array viewed as [m × k]. *)
      contract ~acc:acc32 "contract-f32-1024-tn"
        ~sa:[| 1024; 1024 |]
        ~sb:[| 1024; 1024 |]
        ~layout:(fun (A.Any a) b ->
          (A.Any (Option.get (A.move (M.Permute [| 1; 0 |]) a)), b))
        ~contracting:[| (1, 0) |];
      (* Results of another dtype than acc, from an init: float32 summed in
         int4, and complex64 in complex128, whose copies hold the most kept
         buffers at once. *)
      contract ~init:true ~operands:acc32 ~out:acc32 ~acc:(D.Any D.Int4)
        "contract-f32-i4-256-init" ~sa:[| 256; 256 |] ~sb:[| 256; 256 |]
        ~layout:plain
        ~contracting:[| (1, 0) |];
      contract ~init:true ~operands:(D.Any D.Complex64) ~out:(D.Any D.Complex64)
        ~acc:(D.Any D.Complex128) "contract-c64-c128-256-init"
        ~sa:[| 256; 256 |] ~sb:[| 256; 256 |] ~layout:plain
        ~contracting:[| (1, 0) |];
      (* A dot of 10 Mi elements. *)
      contract ~acc:acc32 "contract-dot-f32-10M"
        ~sa:[| 10 * mib |]
        ~sb:[| 10 * mib |] ~layout:plain
        ~contracting:[| (0, 0) |];
    ]
  (* Decoding: [m] rows against a 4096 × 4096 weight stored as [n × k]. *)
  @ List.map
      (fun m ->
        contract ~acc:acc32
          (Printf.sprintf "contract-f32-m%dx4096x4096" m)
          ~sa:[| m; 4096 |] ~sb:[| 4096; 4096 |] ~layout:plain
          ~contracting:[| (1, 1) |])
      [ 1; 4; 8; 32; 128 ]
  (* Decoding against [n × k] stored keys or weights: a token's attention
     scores against 4096 keys of 64 and its projection from 2880 to 4096,
     in float32 and in bfloat16 into bfloat16, and 4 bfloat16 rows through
     a 4096 × 4096 weight. *)
  @ List.map
      (fun (name, D.Any d, m, n, k) ->
        contract ~operands:(D.Any d) ~out:(D.Any d) ~acc:acc32
          (Printf.sprintf "contract-%s-m%dx%dx%d" name m n k)
          ~sa:[| m; k |] ~sb:[| n; k |] ~layout:plain
          ~contracting:[| (1, 1) |])
      [
        ("f32", acc32, 1, 4096, 64);
        ("bf16", D.Any D.Bfloat16, 1, 4096, 64);
        ("f32", acc32, 1, 4096, 2880);
        ("bf16", D.Any D.Bfloat16, 1, 4096, 2880);
        ("bf16", D.Any D.Bfloat16, 4, 4096, 4096);
      ]
  (* Decoding against [k × n] stored values or weights: a token's
     attention output from 4096 values of 64 and its projection from 2880
     to 4096, in float32 and in bfloat16 into bfloat16, and 4 rows through
     a 4096 × 4096 weight. *)
  @ List.map
      (fun (name, D.Any d, m, n, k) ->
        contract ~operands:(D.Any d) ~out:(D.Any d) ~acc:acc32
          (Printf.sprintf "contract-%s-m%dx%dx%d-kn" name m n k)
          ~sa:[| m; k |] ~sb:[| k; n |] ~layout:plain
          ~contracting:[| (1, 0) |])
      [
        ("f32", acc32, 1, 64, 4096);
        ("bf16", D.Any D.Bfloat16, 1, 64, 4096);
        ("f32", acc32, 1, 4096, 2880);
        ("bf16", D.Any D.Bfloat16, 1, 4096, 2880);
        ("f32", acc32, 4, 4096, 4096);
        ("bf16", D.Any D.Bfloat16, 4, 4096, 4096);
      ]
  (* Attention's backward through a decoded token: 8 heads' products of a depth
     of one, its 4096 keys' scores' gradients by its query's 64. *)
  @ [
      contract ~acc:acc32 "contract-f32-8x4096x64x1" ~batch:[| (0, 0) |]
        ~sa:[| 8; 1; 4096 |] ~sb:[| 8; 1; 64 |] ~layout:plain
        ~contracting:[| (1, 1) |];
    ]
  (* One row against the weight stored as [k × n]. *)
  @ [
      contract ~acc:acc32 "contract-f32-m1x4096x4096-kn" ~sa:[| 1; 4096 |]
        ~sb:[| 4096; 4096 |] ~layout:plain
        ~contracting:[| (1, 0) |];
      (* A token, and 8 tokens, through an MXFP4 weight: lane order's dot
         stages the codes along k, chain order's few rows pack them. *)
      mxfp4 "contract-mxfp4-m1x4096x4096" 1;
      mxfp4 "contract-mxfp4-m8x4096x4096" 8;
      (* 64 tokens through 8 of 32 experts, a mixture of experts' layer. *)
      mxfp4_experts "contract-mxfp4-experts-64x8of32" 64 32;
    ]

(* Reductions and scans of one operand by a monoid, its extreme with its
   position, its logsumexp, mean and variance, and its running mean and
   variance. *)

let identity dt = Nx_kernel.Prog.v ~ins:[| dt |] [| In 0 |] ~outs:[| 0 |]

let reduce name (r : Nx_kernel.reduction) ~axes a (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let (A.Any x) = a () in
      let dt = D.Any (A.dtype x) in
      let s = Iarray.to_array (A.Layout.shape (A.layout x)) in
      let y =
        Iarray.of_list
          (List.filteri (fun i _ -> not (Array.mem i axes)) (Array.to_list s))
      in
      let like () = A.Any (A.create Rig.host (A.dtype x) y) in
      let dsts : A.any iarray =
        match r with
        | Monoid _ | Logsumexp -> [| like () |]
        | Moments -> [| like (); like () |]
        | Arg _ -> [| like (); A.Any (A.create Rig.host D.Int64 y) |]
      in
      let loads : Nx_kernel.load iarray = [| Plain x |] in
      (identity dt, Iarray.of_array s, Iarray.of_array axes,
       Iarray.of_list [ (r, 0) ], loads, dsts))
    (fun (p, shape, axes, rs, loads, dsts) ->
      ok (K.reduce p ~shape ~axes rs ~dsts loads))

(* A max-pool's reduction: 3 × 3 windows at stride 2 over [8; 56; 56; 64]
   float32 channels last, through a padded load of one -∞ each side of the
   spatial axes, its windows' taps reduced. *)
let padded_max name (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let x = filled f32 [| 8; 56; 56; 64 |] in
      let spatial v = Iarray.init 4 (fun a -> if a = 1 || a = 2 then v else 0) in
      let w axis : M.window = { axis; size = 3; step = 2; dilation = 1 } in
      let pad : Nx_kernel.pad =
        { lo = spatial 1; hi = spatial 1; interior = spatial 0;
          windows = Iarray.of_list [ w 1; w 2 ] }
      in
      let load = Nx_kernel.Padded { x; fill = Float.neg_infinity; pad } in
      let dst = A.Any (A.create Rig.host f32 [| 8; 28; 28; 64 |]) in
      ( identity (D.Any f32),
        Iarray.of_list [ 8; 28; 28; 64; 3; 3 ],
        Iarray.of_list [ 4; 5 ],
        Iarray.of_list [ (Nx_kernel.Monoid Max, 0) ],
        Iarray.of_list [ load ],
        Iarray.of_list [ dst ] ))
    (fun (p, shape, axes, rs, loads, dsts) ->
      ok (K.reduce p ~shape ~axes rs ~dsts loads))

(* A depthwise convolution's kernel gradient: [8; 56; 56; 64] float32
   channels last, padded by one each side of the spatial axes and windowed
   3 x 3, times a cotangent broadcast along the taps, summed over the batch
   and the windows, which lead the loop. *)
let padded_wgrad name (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let s = [| 8; 56; 56; 64 |] in
      let x = filled f32 s in
      let spatial v = Iarray.init 4 (fun a -> if a = 1 || a = 2 then v else 0) in
      let w axis : M.window = { axis; size = 3; step = 1; dilation = 1 } in
      let pad : Nx_kernel.pad =
        { lo = spatial 1; hi = spatial 1; interior = spatial 0;
          windows = Iarray.of_list [ w 1; w 2 ] }
      in
      let loop = [| 8; 56; 56; 64; 3; 3 |] in
      let ct = filled f32 [| 8; 56; 56; 64; 1; 1 |] in
      let ct = Option.get (A.move (M.Broadcast (Iarray.of_array loop)) ct) in
      let d = D.Any f32 in
      let p =
        Nx_kernel.Prog.v ~ins:[| d; d |] [| In 0; In 1; Op2 (Binary Mul, 0, 1) |]
          ~outs:[| 2 |]
      in
      let dst = A.Any (A.create Rig.host f32 [| 64; 3; 3 |]) in
      ( p,
        Iarray.of_array loop,
        Iarray.of_list [ 0; 1; 2 ],
        Iarray.of_list [ (Nx_kernel.Monoid Sum, 0) ],
        Iarray.of_list
          [ Nx_kernel.Padded { x; fill = 0.; pad }; Nx_kernel.Plain ct ],
        Iarray.of_list [ dst ] ))
    (fun (p, shape, axes, rs, loads, dsts) ->
      ok (K.reduce p ~shape ~axes rs ~dsts loads))

let scan name r ~axis a (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let (A.Any x) = a () in
      let dt = D.Any (A.dtype x) in
      let s = A.Layout.shape (A.layout x) in
      let results =
        match r with Nx_kernel.Monoid _ | Logsumexp -> 1 | _ -> 2
      in
      ( identity dt,
        (r, 0),
        Iarray.of_list [ Nx_kernel.Plain x ],
        Iarray.init results (fun _ -> A.Any (A.create Rig.host (A.dtype x) s))
      ))
    (fun (p, r, loads, dsts) -> ok (K.scan p ~axis r ~dsts loads))

(* [run] of the log of 1M positive float32 terms but the last, negative,
   its log NaN, into a destination of shape [dst]: a sum or a scan of the
   program finds its first NaN term past all the others. *)
let late_nan name ~dst run (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let n = mib in
      let x =
        A.of_array D.Float32 [| n |]
          (Array.init n (fun i ->
               if i = n - 1 then -1. else 1. +. float_of_int (i mod 1000)))
      in
      let p =
        let d = D.Any f32 in
        Nx_kernel.Prog.v ~ins:[| d |] [| In 0; Op1 (Unary Log, d, 0) |]
          ~outs:[| 1 |]
      in
      ( p,
        Iarray.of_list [ Nx_kernel.Plain x ],
        Iarray.of_list [ A.Any (A.create Rig.host f32 dst) ] ))
    (fun (p, loads, dsts) -> ok (run (module K : Nx_kernel.S) p ~dsts loads))

let reduce_rows =
  let any dt s () = A.Any (filled dt s) in
  let along name dt s axes r = reduce name r ~axes (any dt s) in
  let stated r name =
    [
      along (Printf.sprintf "reduce-%s-f32-1M" name) f32 [| mib |] [| 0 |] r;
      along
        (Printf.sprintf "reduce-%s-f32-1024x1024-axis1" name)
        f32 [| 1024; 1024 |] [| 1 |] r;
    ]
  in
  let running name dt s axis = scan name (Monoid Sum) ~axis (any dt s) in
  let moments name dt s axis = scan name Moments ~axis (any dt s) in
  let windows name dt s ~size ~step r =
    reduce name r ~axes:[| 4; 5 |] (fun () ->
        let w axis = { M.axis; size; step; dilation = 1 } in
        let a = filled dt s in
        A.Any (Option.get (A.move (M.Window [| w 2; w 3 |]) a)))
  in
  let m = mib in
  [
    along "reduce-sum-f32-1M" f32 [| m |] [| 0 |] (Monoid Sum);
    along "reduce-sum-f32-16M" f32 [| 16 * m |] [| 0 |] (Monoid Sum);
    along "reduce-sum-f64-16M" f64 [| 16 * m |] [| 0 |] (Monoid Sum);
    along "reduce-sum-i32-16M" D.Int32 [| 16 * m |] [| 0 |] (Monoid Sum);
    along "reduce-max-f32-16M" f32 [| 16 * m |] [| 0 |] (Monoid Max);
    (* Along an axis whose outputs lie side by side: rows of outputs. *)
    along "reduce-sum-f32-1024x1024-axis0" f32 [| 1024; 1024 |] [| 0 |] (Monoid Sum);
    along "reduce-sum-f32-4096x4096-axis0" f32 [| 4096; 4096 |] [| 0 |] (Monoid Sum);
    (* Along the innermost axis: each output's run into lanes. *)
    along "reduce-sum-f32-1024x1024-axis1" f32 [| 1024; 1024 |] [| 1 |] (Monoid Sum);
    along "reduce-sum-f32-4096x4096-axis1" f32 [| 4096; 4096 |] [| 1 |] (Monoid Sum);
    (* Four terms an output. *)
    along "reduce-sum-f32-1Mx4-axis1" f32 [| m; 4 |] [| 1 |] (Monoid Sum);
    (* Two lanes of terms an output. *)
    along "reduce-sum-f32-32Kx32-axis1" f32 [| m / 32; 32 |] [| 1 |] (Monoid Sum);
    (* Exact monoids of bytes: their runs and blocks along the innermost
       axis, their columns across rows; booleans' Max is any, Min all. *)
    along "reduce-sum-i8-1024x1024-axis1" D.Int8 [| 1024; 1024 |] [| 1 |] (Monoid Sum);
    along "reduce-prod-i8-1024x1024-axis1" D.Int8 [| 1024; 1024 |] [| 1 |] (Monoid Prod);
    along "reduce-sum-i8-1024x1024-axis0" D.Int8 [| 1024; 1024 |] [| 0 |] (Monoid Sum);
    along "reduce-prod-i8-1024x1024-axis0" D.Int8 [| 1024; 1024 |] [| 0 |] (Monoid Prod);
    along "reduce-max-bool-1024x1024-axis1" D.Bool [| 1024; 1024 |] [| 1 |] (Monoid Max);
    along "reduce-min-bool-1024x1024-axis0" D.Bool [| 1024; 1024 |] [| 0 |] (Monoid Min);
    (* No term: the identity filled into each output. *)
    reduce "reduce-sum-f32-1Mx0-axis1" (Monoid Sum) ~axes:[| 1 |]
      (any f32 [| m; 0 |]);
    (* The maximum of each 2x2 window of a pooling layer. *)
    windows "reduce-max-f32-2x2-windows-32x16x26x26" f32 [| 32; 16; 26; 26 |]
      ~size:2 ~step:2 (Monoid Max);
    (* Windows of more than a lane of terms, in runs of five. *)
    windows "reduce-max-f32-5x5-windows-8x64x58x58" f32 [| 8; 64; 58; 58 |]
      ~size:5 ~step:1 (Monoid Max);
    (* Through a padded load, as a max-pool reads its image. *)
    padded_max "reduce-max-f32-3x3s2-padded-8x56x56x64";
    padded_wgrad "reduce-sum-f32-3x3-wgrad-padded-8x56x56x64";
    (* The product and the maximum of each complex64 2x2 window, lanes of
       complex numbers held as arrays. *)
    windows "reduce-prod-c64-2x2-windows-32x16x26x26" D.Complex64
      [| 32; 16; 26; 26 |] ~size:2 ~step:2 (Monoid Prod);
    windows "reduce-max-c64-2x2-windows-32x16x26x26" D.Complex64
      [| 32; 16; 26; 26 |] ~size:2 ~step:2 (Monoid Max);
    running "scan-sum-f64-5M" f64 [| 5 * m |] 0;
    running "scan-sum-f32-4096x1024-axis1" f32 [| 4096; 1024 |] 1;
    running "scan-sum-f32-1024x4096-axis0" f32 [| 1024; 4096 |] 0;
    moments "scan-moments-f32-4096x1024-axis1" f32 [| 4096; 1024 |] 1;
    moments "scan-moments-f32-1024x4096-axis0" f32 [| 1024; 4096 |] 0;
    moments "scan-moments-f32-1M" f32 [| m |] 0;
    moments "scan-moments-f32-5x768x5-axis1" f32 [| 5; 768; 5 |] 1;
    (* A NaN last, which costs what a number does. *)
    scan "scan-moments-f32-1M-late-nan" Moments ~axis:0 (fun () ->
            let x = filled f32 [| m |] in
            A.set x [| m - 1 |] Float.nan;
            A.Any x);
    late_nan "reduce-sum-log-f32-1M-late-nan" ~dst:[||]
          (fun (module K : Nx_kernel.S) p ~dsts l ->
            K.reduce p ~shape:[| mib |] ~axes:[| 0 |] [| (Monoid Sum, 0) |]
              ~dsts l);
    late_nan "scan-sum-log-f32-1M-late-nan" ~dst:[| mib |]
      (fun (module K : Nx_kernel.S) p ~dsts l ->
        K.scan p ~axis:0 (Monoid Sum, 0) ~dsts l);
  ]
  (* The reductions computed by a state of each block. *)
  @ stated (Arg Max) "argmax"
  @ stated Logsumexp "logsumexp"
  @ stated Moments "moments"
  @ [ along "reduce-moments-f64-1M" f64 [| m |] [| 0 |] Moments ]

(* Gathers and scatters. Positions are random unless monotone. *)

let positions n bound f = int64s [| n |] (fun i -> Int64.of_int (f i mod bound))

let random i = (i * 2654435761) lsr 7

(* The setups give the call as a closure over its operands, whose dtype the row
   does not know. *)
let gather_row name ~axis x idx (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let (A.Any x) = x () in
      let idx = idx () in
      let dst = A.create Rig.host (A.dtype x) (A.Layout.shape (A.layout idx)) in
      fun () -> ok (K.gather ~axis ~dst idx x))
    (fun call -> call ())

let scatter_row name c ~axis into idx u (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let (A.Any into) = into () in
      let u = A.expect (A.dtype into) (u ()) and idx = idx () in
      let dst =
        A.create Rig.host (A.dtype into) (A.Layout.shape (A.layout into))
      in
      fun () -> ok (K.scatter c ~unique:false ~axis ~dst ~into idx u))
    (fun call -> call ())

let index_rows =
  let m = mib in
  let any dt s () = A.Any (filled dt s) in
  let flat n bound f () = positions n bound f in
  let rows n w bound () =
    Option.get
      (A.move
         (M.Broadcast [| n; w |])
         (Option.get (A.move (M.Reshape [| n; 1 |]) (positions n bound random))))
  in
  let along n () = int64s [| n; n |] (fun i -> Int64.of_int (random i mod n)) in
  [
    (* A row take, an embedding's lookup: rows of 8 float32. *)
    gather_row "gather-f32-rows-1Mx8" ~axis:0 (any f32 [| m; 8 |]) (rows m 8 m);
    gather_row "gather-f32-16M-monotone" ~axis:0
      (any f32 [| 16 * m |])
      (flat (16 * m) (16 * m) Fun.id);
    gather_row "gather-f64-16M-random" ~axis:0
      (any f64 [| 16 * m |])
      (flat (16 * m) (16 * m) random);
    gather_row "gather-f32-along-axis1-2048x2048" ~axis:1
      (any f32 [| 2048; 2048 |])
      (along 2048);
    scatter_row "scatter-add-f64-16M-into-1M" Add ~axis:0 (any f64 [| m |])
      (flat (16 * m) m random)
      (any f64 [| 16 * m |]);
    scatter_row "scatter-add-f64-16M-into-128" Add ~axis:0 (any f64 [| 128 |])
      (flat (16 * m) 128 random)
      (any f64 [| 16 * m |]);
    scatter_row "scatter-set-f64-16M-into-16M" Set ~axis:0
      (any f64 [| 16 * m |])
      (flat (16 * m) (16 * m) random)
      (any f64 [| 16 * m |]);
    scatter_row "scatter-max-f64-16M-into-1M" Max ~axis:0 (any f64 [| m |])
      (flat (16 * m) m random)
      (any f64 [| 16 * m |]);
    scatter_row "scatter-add-f16-16M-into-1M" Add ~axis:0
      (any D.Float16 [| m |])
      (flat (16 * m) m random)
      (any D.Float16 [| 16 * m |]);
    (* An embedding's gradient: rows of 512 float32 into a table of 32 Ki. *)
    scatter_row "scatter-add-f32-rows-64Kx512" Add ~axis:0
      (any f32 [| 32 * kib; 512 |])
      (rows (64 * kib) 512 (32 * kib))
      (any f32 [| 64 * kib; 512 |]);
  ]

(* Sorts. *)

let sort_row name ~axis ~descending ~k x (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let (A.Any x) = x () in
      let y = Iarray.to_array (A.Layout.shape (A.layout x)) in
      Option.iter (fun k -> y.(axis) <- k) k;
      let y = Iarray.of_array y in
      let values = A.create Rig.host (A.dtype x) y in
      let positions = A.create Rig.host D.Int64 y in
      fun () -> ok (K.sort ~axis ~descending ~values ~positions x))
    (fun call -> call ())

let sort_rows =
  let m = mib in
  let any dt s () = A.Any (filled dt s) in
  (* Keys over the whole of int64's range: SplitMix64's outputs. *)
  let wide n () =
    let mix i =
      let open Int64 in
      let z = mul (of_int (i + 1)) 0x9E3779B97F4A7C15L in
      let z = mul (logxor z (shift_right_logical z 30)) 0xBF58476D1CE4E5B9L in
      let z = mul (logxor z (shift_right_logical z 27)) 0x94D049BB133111EBL in
      logxor z (shift_right_logical z 31)
    in
    A.Any (A.of_array D.Int64 [| n |] (Array.init n mix))
  in
  let sort name ?(descending = false) ?k ~axis x =
    sort_row name ~axis ~descending ~k x
  in
  [
    sort "sort-f32-1M" ~axis:0 (any f32 [| m |]);
    (* 251 values: one byte of span. *)
    sort "sort-i64-1M" ~axis:0 (any D.Int64 [| m |]);
    sort "sort-i64-1M-wide" ~axis:0 (wide m);
    sort "sort-f32-rows-512x512" ~axis:1 (any f32 [| 512; 512 |]);
    (* A mixture of experts' router: the best 4 of 32 per token. *)
    sort "topk-4-of-32-512-rows" ~descending:true ~k:4 ~axis:1
      (any f32 [| 512; 32 |]);
  ]

(* Assemblies and folds. *)

let assemble_row name ~shape ~fill regions pieces (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let pieces = Iarray.of_array (Array.combine regions (pieces ())) in
      let dst =
        A.create Rig.host (A.dtype (snd (Iarray.get pieces 0))) shape
      in
      fun () -> ok (K.assemble ~fill ~dst pieces))
    (fun call -> call ())

let fold_row name ~shape pad x (module K : Nx_kernel.S) =
  row name
    (fun () ->
      let (A.Any x) = x () in
      let dst = A.create Rig.host (A.dtype x) (Iarray.of_array shape) in
      fun () -> ok (K.fold pad ~dst x))
    (fun call -> call ())

let assembly_rows =
  let any s () = A.Any (filled f32 s) in
  let whole d = { M.start = 0; count = d; step = 1 } in
  let n = 512 in
  let conv =
    let w axis = { M.axis; size = 3; step = 1; dilation = 1 } in
    {
      Nx_kernel.lo = [| 0; 0; 1; 1 |];
      hi = [| 0; 0; 1; 1 |];
      interior = [| 0; 0; 0; 0 |];
      windows = [| w 2; w 3 |];
    }
  in
  let image = [| 32; 64; 56; 56 |] in
  let pooled = [| 4; 62; 62; 64 |] in
  [
    assemble_row "assemble-concat-2x-512x512-f32"
          ~shape:[| 2 * n; n |]
          ~fill:0.
          [|
            [| { M.start = 0; count = n; step = 1 }; whole n |];
            [| { M.start = n; count = n; step = 1 }; whole n |];
          |]
          (fun () -> [| filled f32 [| n; n |]; filled f32 [| n; n |] |]);
    assemble_row "assemble-pad-1-of-1022x1022-f32" ~shape:[| 1024; 1024 |]
      ~fill:0.
      [|
        [|
          { M.start = 1; count = 1022; step = 1 };
          { M.start = 1; count = 1022; step = 1 };
        |];
      |]
      (fun () -> [| filled f32 [| 1022; 1022 |] |]);
    (* A grid of many blocks, as a join of groups' results places them:
       what an assembly takes past its copies grows with its pieces. *)
    (let k = 64 in
         let block i j : M.range iarray =
           [|
             { M.start = 4 * i; count = 4; step = 1 };
             { M.start = 16 * j; count = 16; step = 1 };
           |]
         in
         assemble_row "assemble-grid-64x64-of-4x16-f32"
           ~shape:[| 4 * k; 16 * k |]
           ~fill:0.
           (Array.init (k * k) (fun x -> block (x / k) (x mod k)))
           (fun () -> Array.init (k * k) (fun _ -> filled f32 [| 4; 16 |])));
    fold_row "fold-3x3-pad1-f32-32x64x56x56" ~shape:image conv (fun () ->
        any [| 32; 64; 56; 56; 3; 3 |] ());
    (* The cotangent of a 7 by 7 pooling, the taps before the channels in
       memory: 49 taps of each result element. *)
    (let w axis = { M.axis; size = 7; step = 1; dilation = 1 } in
     let zeros : int iarray = [| 0; 0; 0; 0 |] in
     fold_row "fold-7x7-f32-4x62x62x64" ~shape:pooled
       {
         Nx_kernel.lo = zeros;
         hi = zeros;
         interior = zeros;
         windows = [| w 1; w 2 |];
       }
       (fun () ->
         let x = filled f32 [| 4; 56; 56; 7; 7; 64 |] in
         A.Any (Option.get (A.move (M.Permute [| 0; 1; 2; 5; 3; 4 |]) x))));
    (* The adjoint of a slice of half the columns: half the result receives
       no element and is +0. *)
    fold_row "fold-crop-half-cols-f32-4096x4096" ~shape:[| 4096; 4096 |]
      {
        Nx_kernel.lo = [| 0; 0 |];
        hi = [| 0; -2048 |];
        interior = [| 0; 0 |];
        windows = [||];
      }
      (any [| 4096; 2048 |]);
  ]

(* Factorisations and triangular solves. An operand is symmetric, values in [-1,
   1] off its diagonal and n on it, so positive definite and well conditioned; a
   solve's triangle is its Cholesky factor; eig's operand has the same values
   without the symmetry. A pivoting LU's operand has values in [-1, 1] from a
   multiplicative hash of the position and no large diagonal, so that its rows
   interchange: the operand's values repeat every 251 rows, which would make it
   singular. *)

let operand (type v s) ?(dominant = true) ~symmetric (dt : (v, s) D.t) ~batch n
    : (v, s) A.t =
  let v i j = float_of_int ((((i * n) + j) * 7919 mod 251) - 125) /. 125. in
  let hashed k =
    float_of_int (((k * 0x9E3779B1) land 0xFFFFFFFF mod 2001) - 1000) /. 1000.
  in
  let a =
    Array.init (n * n) (fun k ->
        let i = k / n and j = k mod n in
        if not dominant then hashed k
        else if i = j then float_of_int n
        else if symmetric then v (min i j) (max i j)
        else v i j)
  in
  let one = A.of_array D.Float64 [| 1; n; n |] a in
  let src = Option.get (A.move (M.Broadcast [| batch; n; n |]) one) in
  let x = A.create Rig.host dt [| batch; n; n |] in
  cast_into ~dst:x src;
  x

let definite dt ~batch n = operand ~symmetric:true dt ~batch n

(* A routine's row: [call] allocates the destinations of its operands and
   gives the call. *)
let linalg name call (module K : Nx_kernel.S) =
  row name (fun () -> call (module K : Nx_kernel.S)) (fun call -> ok (call ()))

let shape x = Iarray.to_array (A.Layout.shape (A.layout x))
let like x s = A.create Rig.host (A.dtype x) (Iarray.of_array s)

(* [f] of an array of [shape] of the float of [x]'s precision: svd's and
   eigh's values. *)
let real_like (type v s b) (x : (v, s) A.t) shape
    (f : 'r. (float, 'r) A.t -> b) : b =
  let shape = Iarray.of_array shape in
  match A.dtype x with
  | D.Float32 | D.Complex64 -> f (A.create Rig.host f32 shape)
  | _ -> f (A.create Rig.host f64 shape)
let positions_of s = A.create Rig.host D.Int64 (Iarray.of_array s)

let linalg_rows =
  let routine ?(symmetric = true) ?(dominant = true) name call dt ?(batch = 1) n
      =
    let name =
      if batch = 1 then strf "%s-%s-%d" name (short dt) n
      else strf "%s-%s-%dx%d" name (short dt) batch n
    in
    let name = if dominant then name else name ^ "-pivoting" in
    let call k = call k (operand ~dominant ~symmetric dt ~batch n) in
    linalg name call
  in
  let cholesky dt ?batch n =
    routine "cholesky"
      (fun (module K : Nx_kernel.S) a ->
        let dst = like a (Result.get_ok (Nx_kernel.Shape.cholesky (shape a))) in
        fun () -> K.cholesky Lower ~dst a)
      dt ?batch n
  in
  let lu ?(dominant = true) dt ?batch n =
    routine ~symmetric:dominant ~dominant "lu"
      (fun (module K : Nx_kernel.S) a ->
        let y, p, q = Result.get_ok (Nx_kernel.Shape.lu (shape a)) in
        let lu = like a y and pivots = positions_of p and perm = positions_of q in
        fun () -> K.lu ~lu ~pivots ~perm a)
      dt ?batch n
  in
  let qr dt ?batch n =
    routine "qr"
      (fun (module K : Nx_kernel.S) a ->
        let q, r = Result.get_ok (Nx_kernel.Shape.qr Reduced (shape a)) in
        let q = like a q and r = like a r in
        fun () -> K.qr ~q ~r a)
      dt ?batch n
  in
  let eigh dt ?batch n =
    routine "eigh"
      (fun (module K : Nx_kernel.S) a ->
        let w, v = Result.get_ok (Nx_kernel.Shape.eigh (shape a)) in
        let v = like a v in
        real_like a w (fun w () -> K.eigh ~w ~v a))
      dt ?batch n
  in
  let eigvalsh dt ?batch n =
    routine "eigvalsh"
      (fun (module K : Nx_kernel.S) a ->
        let w, _ = Result.get_ok (Nx_kernel.Shape.eigh (shape a)) in
        real_like a w (fun w () -> K.eigh ~w a))
      dt ?batch n
  in
  let svd dt ?batch n =
    routine "svd"
      (fun (module K : Nx_kernel.S) a ->
        let s, u, vh = Result.get_ok (Nx_kernel.Shape.svd Reduced (shape a)) in
        let u = like a u and vh = like a vh in
        real_like a s (fun s () -> K.svd ~s ~vectors:(~u, ~vh) a))
      dt ?batch n
  in
  let svdvals dt ?batch n =
    routine "svdvals"
      (fun (module K : Nx_kernel.S) a ->
        let s, _, _ =
          Result.get_ok (Nx_kernel.Shape.svd Reduced (shape a))
        in
        real_like a s (fun s () -> K.svd ~s a))
      dt ?batch n
  in
  (* float64 alone: its results are complex128. *)
  let eig ?batch n =
    routine ~symmetric:false "eig"
      (fun (module K : Nx_kernel.S) a ->
        let w, v = Result.get_ok (Nx_kernel.Shape.eigh (shape a)) in
        let make s = A.create Rig.host D.Complex128 (Iarray.of_array s) in
        let w = make w and v = make v in
        fun () -> K.eig ~w ~v a)
      f64 ?batch n
  in
  let solve n r =
    let call (module K : Nx_kernel.S) =
      let l = A.create Rig.host f64 [| 1; n; n |] in
      ok (Nx_cpu.cholesky Lower ~dst:l (definite f64 ~batch:1 n));
      let b = filled f64 [| 1; n; r |] in
      let y =
        Result.get_ok (Nx_kernel.Shape.solve_triangular (shape l) (shape b))
      in
      let dst = like b y in
      fun () ->
        K.solve_triangular Lower ~adjoint:false ~unit_diagonal:false ~dst l b
    in
    linalg (strf "trsm-f64-%dx%d" n r) call
  in
  let qr_complete batch m n =
    let call (module K : Nx_kernel.S) =
      let a = filled f64 [| batch; m; n |] in
      let q, r = Result.get_ok (Nx_kernel.Shape.qr Complete (shape a)) in
      let q = like a q and r = like a r in
      fun () -> K.qr ~q ~r a
    in
    linalg (strf "qr-f64-%dx%dx%d-complete" batch m n) call
  in
  [
    cholesky f64 32;
    cholesky f64 256;
    cholesky f64 1024;
    cholesky f32 1024;
    cholesky D.Complex128 256;
    cholesky f64 ~batch:1024 32;
    cholesky f64 ~batch:32 32;
    cholesky D.Complex128 ~batch:8 32;
    cholesky D.Complex128 ~batch:4 48;
    solve 256 16;
    solve 1024 1024;
    lu f64 256;
    lu f64 1024;
    lu ~dominant:false f64 1024;
    lu f32 1024;
    lu D.Complex128 256;
    lu f64 ~batch:16 32;
    qr f64 256;
    qr f64 1024;
    qr D.Complex128 256;
    qr f32 ~batch:16 32;
    qr_complete 8 64 16;
    eigh f64 64;
    eigh f64 256;
    eigh f64 1024;
    eigh f64 ~batch:64 32;
    eigvalsh f64 1024;
    eigvalsh D.Complex128 512;
    svd f64 64;
    svd f64 256;
    svd f64 1024;
    svd f64 ~batch:64 32;
    svd D.Complex128 512;
    svdvals f64 1024;
    svdvals D.Complex128 512;
    eig 64;
    eig 256;
    eig ~batch:64 32;
  ]

let rows =
  copy_rows @ cast_rows @ apply_rows @ contract_rows @ reduce_rows @ index_rows
  @ sort_rows @ assembly_rows @ linalg_rows

(* A program of every product of 500 sums by 500 others: nodes that differ only
   in which pair they read, which a poor hash of a pair searches for ten times
   as long. *)
let products () =
  let module E = Nx_kernel.Prog.E in
  let sums k =
    let x = E.input k D.Float64 in
    Array.init 500 (fun i -> E.add x (E.const D.Float64 (float i)))
  in
  let a = sums 0 and b = sums 1 in
  Iarray.init 250_000 (fun i -> E.any (E.mul a.(i / 500) b.(i mod 500)))

let lowerings =
  Thumper.group "prog"
    [
      Thumper.bench_with_setup "of_exprs-products-500x500" ~setup:products
        (fun outs ->
          let f64 = D.Any D.Float64 in
          Nx_kernel.Prog.of_exprs ~ins:[| f64; f64 |] outs);
    ]

(* A backend: its rows. *)
let backend name kernels =
  Thumper.group name (List.map (fun r -> r kernels) rows)

(* Each case warms up for 20 ms, at least three batches after its calibration,
   in place of thumper's 100 ms: the suite's cases, most of them a few
   microseconds, spent a third of their time warming up.

   A trial may take 30 s. cpu/contract-f32-4096, the square product past
   every cache and over two panels of b's columns (3072 a panel on AVX2,
   2048 on the M1's AMX), takes about 0.53 s a call on two cores, and its
   trial outlasts thumper's 10 s; a square whose trial fits them spans one
   panel on AVX2 or fits in the M1 Max's 48 MiB system cache. *)
let config = Thumper.Config.(default |> warmup 0.02 |> deadline 30.)

let () =
  exit
  @@ Thumper.run "nx_kernels" ~config
       [ lowerings; backend "cpu" (module Nx_cpu : Nx_kernel.S) ]
