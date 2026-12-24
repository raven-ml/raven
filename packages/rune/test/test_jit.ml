(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.jit: a compiled call computes eager's values within rune.mli's classes,
   exact functions bit for bit, every NaN read as one, and the others within
   their bounds, and the readers of one value read the same bits; a call
   retraces exactly when its key changes; inside it reads and keyless draws
   raise, naming Rune.jit. *)

open Windtrap
open Rune_support
open Operand
open Witness
module T = Nx.Ptree

let invalid ~sub f = raises_match (Exn.invalid_arg ~sub) f
let f32 = Nx.float32
let f64 = Nx.float64
let v xs = Nx.create f32 [| Array.length xs |] xs
let pair_fn () = T.(tensor @-> tensor @-> returns tensor)

(* A check that [ok] holds of [x], on the host, another set than the program's,
   which the compiler declines, so that the call evaluates. The check is an
   operation: a program of operations alone keeps its donations. *)
let declining ok x =
  let flags = Nx.place Nx.Host.on (ok x) in
  Nx.check T.tensor flags flags (fun _ _ -> Exit)
let v64 xs = Nx.create f64 [| Array.length xs |] xs
let offset (o : Operand.t) = match o.view with Offset _ -> true | _ -> false

(* [compiled f] is [f ()]'s outcome, once it ran its compiled calls compiled. No
   program here holds what rune.mli lists as evaluated, so an evaluated call is
   a declined lowering, and fails. *)
let compiled f =
  let before = Rune.evaluations () in
  let r = outcome f in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  r

(* Placements, printed as {!Nx.Placement.pp} prints them. *)
let placement_t () = Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal

(* Buffers, equal where their memory overlaps, printed as the byte they start
   at. *)
let memory_t =
  Testable.make
    ~pp:(fun ppf b ->
      Format.fprintf ppf "%s at %d"
        (Rig.name (Rig.Buffer.device b))
        (Rig.Buffer.offset b))
    ~equal:Rig.Buffer.overlaps

(* Exact compositions *)

type case =
  | Case :
      (float, 's) Nx.dtype * int array * Operand.t * Operand.t * Expr.t
      -> case

let case s e =
  let open Gen in
  let* x = draw s and+ y = draw s in
  let+ (Nx.Dtype.Any dt) =
    of_list [ Nx.Dtype.Any Nx.float32; Any Nx.float64 ]
  in
  match Nx.Dtype.kind dt with
  | Float -> Case (dt, s, x, y, Expr.exact e)
  | _ -> assert false

let drawn shape =
  let open Gen in
  let* s = shape in
  let* e = Expr.gen ~rank:(Array.length s) in
  case s e

(* The shapes of a single element, which [shape] draws too rarely for every run
   of 104 cases to meet one. *)
let single = Gen.of_list [ [||]; [| 1 |]; [| 1; 1 |]; [| 1; 1; 1 |] ]

(* Eager refuses a maximum over an empty axis whose result has an element: a
   shape empty along [a] alone, under [max~a]. Drawn on its own, since a drawn
   shape and function rarely meet so. *)
let refusing =
  let open Gen in
  let* r = int_range 1 3 in
  let* a = int_range 0 (r - 1)
  and+ dims = array ~size:(constant r) (int_range 1 4) in
  let s = Array.mapi (fun i d -> if i = a then 0 else d) dims in
  let* e = Expr.gen ~rank:r in
  case s (Un (Max a, e))

let cases =
  let open Gen in
  frequency [ (3, drawn shape); (1, drawn single); (1, refusing) ]
  |> with_pp (fun ppf (Case (dt, s, x, y, e)) ->
      Format.fprintf ppf "%a %a, x %a, y %a: %a" Nx.pp_dtype dt pp_shape s
        pp_view x.view pp_view y.view Expr.pp e)

let rec reduces : Expr.t -> bool = function
  | X | Y | K _ -> false
  | Un (Max _, _) -> true
  | Un (_, e) -> reduces e
  | Bin (_, e, e') -> reduces e || reduces e'

let refused = function Raised _ -> true | Value _ -> false

(* [f] compiled over [x], described by [s], gives [eager], [f]'s outcome read by
   [read] and compared by [t]. A call eager refuses compiles alone, so that the
   program it raises in holds no other. *)
let checking t eager s x read f =
  Batch.check ~alone:(refused eager) (Batch.call s x T.tensor f read)
    (fun compiled -> equal (outcome_t t) eager (outcome compiled))

let exact (Case (dt, s, xo, yo, e)) =
  let x = make dt s xo and y = make dt s yo in
  cover "a zero-size shape" (numel s = 0);
  cover "a one-element shape" (numel s = 1 && Array.length s > 0);
  cover "a 0-d shape" (Array.length s = 0);
  cover "a view operand" (xo.view <> Plain || yo.view <> Plain);
  cover "an offset operand" (offset xo || offset yo);
  cover "a permuted operand" (xo.view = Permuted || yo.view = Permuted);
  cover "a reduction" (reduces e);
  cover "a composition of over 6 functions" (Expr.size e > 6);
  let f (x, y) = Expr.eval x y e in
  let eager = outcome (fun () -> bits (f (x, y))) in
  cover "a refused operation" (refused eager);
  checking bits_t eager T.(pair tensor tensor) (x, y) bits f

(* A case draws eight functions, which compile to one program. *)
let law cs =
  Compiled.here ();
  Batch.checks (List.map exact cs)

(* Every dtype, through the functions every dtype has that it computes
   exactly. *)
type any_case =
  | Any_case :
      ('v, 's) Nx.dtype * int array * Operand.t * Operand.t * Expr.t
      -> any_case

let any_cases =
  let open Gen in
  (let* s = shape in
   let* e = Expr.gen ~rank:(Array.length s) in
   let* x = draw s and+ y = draw s in
   let+ (Nx.Dtype.Any dt) = of_list Nx.Dtype.all in
   Any_case (dt, s, x, y, Expr.exact_at dt (Expr.generic e)))
  |> with_pp (fun ppf (Any_case (dt, s, x, y, e)) ->
      Format.fprintf ppf "%a %a, x %a, y %a: %a" Nx.pp_dtype dt pp_shape s
        pp_view x.view pp_view y.view Expr.pp e)

let exact_any (Any_case (dt, s, xo, yo, e)) =
  let x = make dt s xo and y = make dt s yo in
  let kind : type v. v Nx.Dtype.kind -> string = function
    | Float ->
        if Nx.Dtype.equal dt Nx.float64 || Nx.Dtype.equal dt Nx.float32 then
          "wide float"
        else "narrow float"
    | Complex -> "complex"
    | Signed | Unsigned -> "integer"
    | Boolean -> "boolean"
  in
  let k = kind (Nx.Dtype.kind dt) in
  List.iter
    (fun c -> cover ("a " ^ c ^ " dtype") (k = c))
    [ "narrow float"; "complex"; "integer"; "boolean" ];
  cover "a sub-byte dtype" (Nx.Dtype.bits dt < 8);
  let f (x, y) = Expr.eval x y e in
  let eager = outcome (fun () -> codes (f (x, y))) in
  checking codes_t eager T.(pair tensor tensor) (x, y) codes f

(* A case draws eight functions, which compile to one program. *)
let law_any cs =
  Compiled.here ();
  Batch.checks (List.map exact_any cs)

(* Sums

   A compiled sum gives eager's bits, an [init]'s included, at every float
   dtype: a reduction, a running sum, a product, a contraction, a convolution
   and its transpose, a correlation, a scatter's [Add], a segment's and a
   range's sum, a combination of patches, a product of a packed weight, of rows
   through experts, of rows by the matrices their ids name
   ([Nx.matmul_segments]) and of a contraction grouped along its pair. The terms
   are small multiples of [1/4], zeros of each sign, infinities and NaN, whose
   sums are exact in every order, so the bits owed are those nx.mli states: a
   sum from [+0], an [init] added to the products' sum, a scatter's target with
   no [+0] added. *)

type apply = {
  f : 'v 's. ('v, 's, Nx.host) Nx.t list -> ('v, 's, Nx.host) Nx.t;
}

type summed = {
  name : string;
  shapes : int array list;  (** The operands', an [init]'s last. *)
  factors : bool;  (** Whether the second operand multiplies the first. *)
  init : bool;  (** Whether the last operand is an [init]. *)
  terms : int;  (** The most terms an element of the result sums. *)
  real : bool;  (** Whether it compiles at real dtypes alone. *)
  form : string option;  (** Its form among [forms], if one. *)
  apply : apply;
}

(* How a case draws its operands. [Negative_zeros]: every term and [init] [-0],
   every factor [1]; [Cancelling]: terms [1] and [-1] in turn, factors [1], an
   [init] [-0]; [Mixed]: each element drawn. *)
type terms = Negative_zeros | Cancelling | Mixed

type exact_sum =
  | Exact_sum :
      ('v, 's) Nx.dtype * summed * terms * Operand.value array list
      -> exact_sum

let summed ?(factors = false) ?(init = false) ?(real = false) ?form name ~terms
    shapes apply =
  { name; shapes; factors; init; terms; real; form; apply }

let int64s xs =
  Nx.create Nx.int64 [| Array.length xs |] (Array.map Int64.of_int xs)

let pp_array pp ppf a =
  Format.fprintf ppf "[%a]"
    (Format.pp_print_array
       ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
       pp)
    a

let pp_ints = pp_array Format.pp_print_int
let from init = if init then " from init" else ""
let initial = function [ _; _; i ] -> Some i | _ -> None

let operands = function
  | a :: b :: _ -> (a, b)
  | _ -> invalid_arg "a sum of two operands"

let from_shape = function
  | None -> ""
  | Some s -> Format.asprintf " from %a" pp_shape s

let pattern = Nx.Pattern.v "m k, k p -> m p | k"

let contraction_sum ~m ~k ~p init =
  summed ~factors:true ~init:(Option.is_some init)
    (Printf.sprintf "contract %dx%d by %dx%d%s" m k k p (from_shape init))
    ~terms:k
    ([ [| m; k |]; [| k; p |] ] @ Option.to_list init)
    {
      f =
        (fun xs ->
          let a, b = operands xs in
          Nx.contract ?init:(initial xs) (Nx.dtype a) pattern a b);
    }

(* A depthwise convolution sums one channel's taps; another, every channel's of
   its group. *)
let groups ~depthwise c o = if depthwise then (c, c, 1) else (1, o, c)

let convolution_sum ~depthwise ~s ~t ~c ~o init =
  let groups, o, cg = groups ~depthwise c o in
  summed ~factors:true ~init
    (Printf.sprintf "conv of %d by %d, %d to %d channels in %d groups%s" s t c o
       groups (from init))
    ~terms:(t * cg)
    ([ [| 1; s; c |]; [| o; t; cg |] ] @ if init then [ [| o |] ] else [])
    {
      f =
        (fun xs ->
          let x, w = operands xs in
          Nx.conv ?init:(initial xs) ~groups x w);
    }

let transposed_sum ~depthwise ~s ~t ~c ~o init =
  let groups, o, cg = groups ~depthwise c o in
  summed ~factors:true ~init
    (Printf.sprintf
       "conv_transpose of %d by %d, %d to %d channels in %d groups%s" s t o c
       groups (from init))
    ~terms:(t * o / groups)
    ([ [| 1; s; o |]; [| o; t; cg |] ] @ if init then [ [| c |] ] else [])
    {
      f =
        (fun xs ->
          let x, w = operands xs in
          Nx.conv_transpose ?init:(initial xs) ~groups x w);
    }

(* The forms of the segmented and packed products, each of which the law reaches
   with an [init] of [-0] over products of [-0]. *)
let packed = "Nx_quant.apply"
let few_experts = "Nx_quant.apply_experts, fewer rows than experts"
let many_experts = "Nx_quant.apply_experts, as many rows as experts or more"
let few_rows = "Nx.matmul_segments, fewer rows than matrices"
let many_rows = "Nx.matmul_segments, as many rows as matrices or more"
let grouped = "a contraction grouped along its pair"
let forms = [ packed; few_experts; many_experts; few_rows; many_rows; grouped ]

(* An MXFP4 weight of shape [s] whose values are all [1]: the code [2] at the
   scale byte [127]. A row's products are then its elements. *)
let ones_mxfp4 s =
  let r = Array.length s in
  let lead = Array.sub s 0 (r - 1) and k = s.(r - 1) in
  let codes = Nx.full Nx.uint8 (Array.append lead [| k / 2 |]) 0x22 in
  let scales = Nx.full Nx.uint8 (Array.append lead [| k / 32 |]) 127 in
  Nx_quant.mxfp4 ~scales codes

type floats = {
  floats : 's. (float, 's, Nx.host) Nx.t list -> (float, 's, Nx.host) Nx.t;
}

(* [at_floats f] is [f], which takes the real float dtypes alone. *)
let at_floats { floats } =
  let f (type v s) (xs : (v, s, Nx.host) Nx.t list) : (v, s, Nx.host) Nx.t =
    match xs with
    | [] -> invalid_arg "a product of no operand"
    | x :: _ -> (
        match Nx.Dtype.kind (Nx.dtype x) with
        | Float -> floats xs
        | _ -> invalid_arg "a packed product at a real float dtype")
  in
  { f }

(* [m] rows of [k] through a weight of [n] outputs. *)
let packed_sum ~m ~n ~k init =
  let w = ones_mxfp4 [| n; k |] in
  summed ~real:true ~init:(Option.is_some init) ~form:packed
    (Printf.sprintf "apply %dx%d to %d outputs%s" m k n (from_shape init))
    ~terms:k
    ([ [| m; k |] ] @ Option.to_list init)
    (at_floats
       {
         floats =
           (fun xs -> Nx_quant.apply ?init:(List.nth_opt xs 1) w (List.hd xs));
       })

let in_group ~g i = i >= 0 && i < g

(* Rows of [k], row [p] through expert [ids.(p)] of [e], each of [n] outputs. *)
let experts_sum ~e ~n ~k ids init =
  let s = Array.length ids in
  let w = ones_mxfp4 [| e; n; k |] in
  summed ~real:true ~init:(Option.is_some init)
    ~form:(if s < e then few_experts else many_experts)
    (Format.asprintf "apply_experts at %a of %d experts, %d to %d outputs%s"
       pp_ints ids e k n (from_shape init))
    ~terms:(if Array.exists (in_group ~g:e) ids then k else 0)
    ([ [| s; k |] ] @ Option.to_list init)
    (at_floats
       {
         floats =
           (fun xs ->
             Nx_quant.apply_experts ?init:(List.nth_opt xs 1) ~ids:(int64s ids)
               w (List.hd xs));
       })

(* The contraction of [a] and [b], the first two of [xs], by the pair
   [contracting], from [init], the third if any, in groups by [segments]. *)
let segmented ~contracting segments xs =
  let a, b = operands xs in
  let dt = Nx.dtype a in
  let acc : Nx.Dtype.any = if Nx.Dtype.equal dt f64 then Any f64 else Any f32 in
  Nx.Prim.eval ~by:"test"
    (Contract
       {
         batch = Iarray.of_list [];
         contracting = Iarray.of_list [ contracting ];
         acc;
         out = dt;
         a;
         b;
         init = initial xs;
         a_scale = None;
         b_scale = None;
         segments = Some segments;
         sum = false;
       })

(* Rows of [k], row [p] by matrix [ids.(p)] of [g], each of [n] outputs. *)
let rows_sum ~g ~n ~k ids init =
  let s = Array.length ids in
  summed ~factors:true ~real:true ~init:(Option.is_some init)
    ~form:(if s < g then few_rows else many_rows)
    (Format.asprintf "matmul_segments at %a of %d matrices, %d to %d outputs%s"
       pp_ints ids g k n (from_shape init))
    ~terms:(if Array.exists (in_group ~g) ids then k else 0)
    ([ [| s; k |]; [| g; k; n |] ] @ Option.to_list init)
    {
      f =
        (fun xs ->
          let a, w = operands xs in
          Nx.matmul_segments ?init:(initial xs) (int64s ids) a w);
    }

(* [m] rows of [k] by a vector of [k], index [r] in group [ids.(r)] of [g]: each
   group's own sum, the result's leading axis. *)
let grouped_sum ~m ~g ids init =
  let k = Array.length ids in
  let count e = Array.fold_left (fun n i -> if i = e then n + 1 else n) 0 ids in
  let terms = List.fold_left (fun t e -> Int.max t (count e)) 0 in
  summed ~factors:true ~real:true ~init ~form:grouped
    (Format.asprintf "contract %dx%d by %d in groups %a of %d%s" m k k pp_ints
       ids g (from init))
    ~terms:(terms (List.init g Fun.id))
    ([ [| m; k |]; [| k |] ] @ if init then [ [| g; m |] ] else [])
    {
      f =
        (fun xs ->
          segmented ~contracting:(1, 0)
            (Contracting { ids = int64s ids; groups = g; pair = 0 })
            xs);
    }

(* One function of each family. *)
let summeds =
  let open Gen in
  let count =
    frequency
      [ (1, constant 0); (2, int_range 1 4); (2, of_list [ 7; 40; 100 ]) ]
  in
  let reduction =
    let+ n = count in
    summed
      (Printf.sprintf "sum of %d" n)
      ~terms:n [ [| n |] ]
      { f = (fun xs -> Nx.sum (List.hd xs)) }
  in
  let running =
    let+ n = count in
    summed
      (Printf.sprintf "cumsum of %d" n)
      ~terms:n [ [| n |] ]
      { f = (fun xs -> Nx.cumsum ~axis:0 (List.hd xs)) }
  in
  let product =
    let+ n = count in
    summed ~real:true
      (Printf.sprintf "prod of %d" n)
      ~terms:n [ [| n |] ]
      { f = (fun xs -> Nx.prod (List.hd xs)) }
  in
  let contraction =
    let* m = int_range 1 3 and+ k = count and+ p = int_range 1 3 in
    let+ init = of_list [ None; Some [||]; Some [| m; p |] ] in
    contraction_sum ~m ~k ~p init
  in
  let convolution =
    let+ depthwise = bool
    and+ t = int_range 0 3
    and+ extra = int_range 0 3
    and+ c = int_range 1 2
    and+ o = int_range 1 2
    and+ init = bool in
    convolution_sum ~depthwise ~s:(Int.max 1 (t + extra)) ~t ~c ~o init
  in
  let transposed =
    let+ depthwise = bool
    and+ t = int_range 1 3
    and+ s = int_range 1 3
    and+ c = int_range 1 2
    and+ o = int_range 1 2
    and+ init = bool in
    transposed_sum ~depthwise ~s ~t ~c ~o init
  in
  let applied =
    let* m = int_range 1 2 and+ n = int_range 1 2 in
    let+ k = of_list [ 32; 64 ]
    and+ init = of_list [ None; Some [||]; Some [| n |]; Some [| m; n |] ] in
    packed_sum ~m ~n ~k init
  in
  let experts =
    let* e = int_range 1 3 and+ s = int_range 1 6 and+ n = int_range 1 2 in
    let+ ids = array ~size:(constant s) (int_range (-1) e)
    and+ init = of_list [ None; Some [||]; Some [| n |]; Some [| s; n |] ] in
    experts_sum ~e ~n ~k:32 ids init
  in
  let rows =
    let* g = int_range 1 3 and+ s = int_range 1 6 and+ n = int_range 1 2 in
    let+ ids = array ~size:(constant s) (int_range (-1) g)
    and+ k = int_range 0 4
    and+ init = of_list [ None; Some [||]; Some [| n |]; Some [| s; n |] ] in
    rows_sum ~g ~n ~k ids init
  in
  let by_groups =
    let* k = int_range 1 6 and+ g = int_range 1 3 in
    let+ ids = array ~size:(constant k) (int_range (-1) g)
    and+ m = int_range 1 2
    and+ init = bool in
    grouped_sum ~m ~g ids init
  in
  let correlation =
    let+ n = int_range 1 5 and+ k = int_range 1 4 in
    summed ~factors:true
      (Printf.sprintf "correlate %d with %d" n k)
      ~terms:k [ [| n |]; [| k |] ]
      {
        f =
          (fun xs ->
            let x, k = operands xs in
            Nx.correlate ~padding:`Full x k);
      }
  in
  let scatter =
    let* n = int_range 1 3 and+ k = int_range 0 6 in
    let+ at = array ~size:(constant k) (int_range 0 (n - 1)) in
    summed
      (Format.asprintf "scatter Add at %a into %d" pp_ints at n)
      ~terms:(k + 1) [ [| n |]; [| k |] ]
      {
        f =
          (fun xs ->
            let x, u = operands xs in
            Nx.scatter ~combine:Add ~axis:0 (int64s at) u x);
      }
  in
  let segments =
    let* k = int_range 0 6 and+ g = int_range 1 3 in
    let+ ids = array ~size:(constant k) (int_range (-1) (g - 1)) in
    summed
      (Format.asprintf "reduce_segments Add of %a into %d" pp_ints ids g)
      ~terms:k [ [| k |] ]
      {
        f =
          (fun xs ->
            Nx.reduce_segments Add ~segments:g (int64s ids) (List.hd xs));
      }
  in
  let ranges =
    let* k = int_range 0 6 and+ r = int_range 1 3 in
    let bound = array ~size:(constant r) (int_range (-1) (k + 1)) in
    let+ lo = bound and+ hi = bound in
    summed
      (Format.asprintf "reduce_ranges Add of %d from %a to %a" k pp_ints lo
         pp_ints hi)
      ~terms:k [ [| k |] ]
      {
        f =
          (fun xs ->
            Nx.reduce_ranges Add ~lo:(int64s lo) ~hi:(int64s hi) (List.hd xs));
      }
  in
  let patches =
    let+ w = int_range 1 3 and+ l = int_range 1 4 in
    let n = l + w - 1 in
    summed
      (Printf.sprintf "combine_patches of %d windows of %d" l w)
      ~terms:w
      [ [| 1; w; l |] ]
      {
        f =
          (fun xs ->
            Nx.combine_patches ~output_size:[| n |] ~kernel_size:[| w |]
              (List.hd xs));
      }
  in
  [
    reduction;
    running;
    product;
    contraction;
    convolution;
    transposed;
    correlation;
    scatter;
    segments;
    ranges;
    patches;
    applied;
    experts;
    rows;
    by_groups;
  ]

let sum_pool = [ -0.; 0.; 1.; -1.; 2.; -2.; 0.5; Float.infinity; Float.nan ]

let float_dtypes ~real =
  List.filter
    (fun (Nx.Dtype.Any dt) ->
      match Nx.Dtype.kind dt with
      | Float -> true
      | Complex -> not real
      | _ -> false)
    Nx.Dtype.all

let rec every = function
  | [] -> Gen.constant []
  | g :: gs ->
      let open Gen in
      let+ x = g and+ xs = every gs in
      x :: xs

(* Operand [i] of [op], of [n] elements, as [terms] fixes them. *)
let fixed ~complex op terms i n =
  let real x = if complex then Operand.C (x, 0.) else F x in
  let zero = if complex then Operand.C (-0., -0.) else F (-0.) in
  let factor = op.factors && i = 1
  and init = op.init && i = List.length op.shapes - 1 in
  match terms with
  | Mixed -> invalid_arg "fixed: drawn elements"
  | _ when factor -> Array.make n (real 1.)
  | Negative_zeros -> Array.make n zero
  | Cancelling when init -> Array.make n zero
  | Cancelling -> Array.init n (fun j -> real (if j mod 2 = 0 then 1. else -1.))

let sum_values ~complex op terms =
  let open Gen in
  let element =
    let x = of_list sum_pool in
    if complex then
      let+ re = x and+ im = x in
      Operand.C (re, im)
    else
      let+ x = x in
      Operand.F x
  in
  let fill i s =
    let n = numel s in
    match terms with
    | Mixed -> array ~size:(constant n) element
    | _ -> constant (fixed ~complex op terms i n)
  in
  every (List.mapi fill op.shapes)

let pp_terms ppf t =
  Format.pp_print_string ppf
    (match t with
    | Negative_zeros -> "negative zeros"
    | Cancelling -> "cancelling"
    | Mixed -> "mixed")

let pp_exact_sum ppf (Exact_sum (dt, op, terms, values)) =
  Format.fprintf ppf "%a %s, %a: %a" Nx.pp_dtype dt op.name pp_terms terms
    (Format.pp_print_list ~pp_sep:Format.pp_print_space
       (pp_array Operand.pp_value))
    values

(* One case of each function, at its own dtype and operands. *)
let exact_sums =
  let open Gen in
  let case op =
    let* op = op
    and+ terms =
      frequency
        [
          (3, constant Negative_zeros);
          (1, constant Cancelling);
          (2, constant Mixed);
        ]
    in
    let* (Nx.Dtype.Any dt) = of_list (float_dtypes ~real:op.real) in
    let complex = match Nx.Dtype.kind dt with Complex -> true | _ -> false in
    let+ values = sum_values ~complex op terms in
    Exact_sum (dt, op, terms, values)
  in
  every (List.map case summeds)
  |> with_pp (fun ppf cs ->
      Format.fprintf ppf "@[<v>%a@]"
        (Format.pp_print_list ~pp_sep:Format.pp_print_cut pp_exact_sum)
        cs)

let summing (Exact_sum (dt, op, terms, values)) =
  let xs =
    List.map2
      (fun s values -> make dt s { view = Plain; values })
      op.shapes values
  in
  (* What the operands hold: a narrow dtype stores a drawn NaN or infinity as
     another value. *)
  let holds p = List.exists (fun x -> Nx.item [] (Nx.any (p x))) xs in
  let complex = match Nx.Dtype.kind dt with Complex -> true | _ -> false in
  let negative_zeros = op.init && terms = Negative_zeros && op.terms > 0 in
  cover "a complex dtype" complex;
  cover "a narrow float dtype" ((not complex) && Nx.Dtype.bits dt < 32);
  cover "an init of -0 over products of -0" negative_zeros;
  List.iter
    (fun (Nx.Dtype.Any d) ->
      cover
        (Format.asprintf "an init of -0 over products of -0 at %a" Nx.pp_dtype d)
        (negative_zeros && Nx.Dtype.equal d dt))
    (float_dtypes ~real:false);
  List.iter
    (fun f ->
      cover
        ("an init of -0 over products of -0 in " ^ f)
        (negative_zeros && op.form = Some f))
    forms;
  cover "terms all -0, no init"
    ((not op.init) && terms = Negative_zeros && op.terms > 0);
  cover "a cancellation" (terms = Cancelling && op.terms > 1);
  cover "no term" (op.terms = 0);
  cover "one term" (op.terms = 1);
  cover "over 32 terms" (op.terms > 32);
  cover "a NaN" (holds Nx.isnan);
  cover "an infinity" (holds Nx.isinf);
  let eager = outcome (fun () -> codes (op.apply.f xs)) in
  checking codes_t eager T.(list tensor) xs codes op.apply.f

(* At each float dtype, an [init] of [-0] over products of [-0] in each family
   that takes an [init] and compiles there. Drawn, a dtype misses it in some
   runs. *)
let negative_zeros_at =
  List.map
    (fun (Nx.Dtype.Any dt) ->
      let complex = Nx.Dtype.is Complex dt in
      let real =
        [
          packed_sum ~m:1 ~n:2 ~k:32 (Some [| 2 |]);
          experts_sum ~e:3 ~n:2 ~k:32 [| 2; 0 |] (Some [| 2; 2 |]);
          experts_sum ~e:2 ~n:2 ~k:32 [| 1; 1; 0; 1 |] (Some [| 2 |]);
          rows_sum ~g:3 ~n:2 ~k:2 [| 2; 0 |] (Some [| 2; 2 |]);
          rows_sum ~g:2 ~n:2 ~k:3 [| 1; 1; 0; 1 |] (Some [| 2 |]);
          grouped_sum ~m:2 ~g:2 [| 0; 0 |] true;
        ]
      in
      let ops =
        [
          contraction_sum ~m:2 ~k:3 ~p:2 (Some [| 2; 2 |]);
          convolution_sum ~depthwise:false ~s:3 ~t:2 ~c:2 ~o:1 true;
          transposed_sum ~depthwise:false ~s:2 ~t:2 ~c:1 ~o:2 true;
        ]
        @ if complex then [] else real
      in
      let values op =
        List.mapi
          (fun i s -> fixed ~complex op Negative_zeros i (numel s))
          op.shapes
      in
      List.map (fun op -> Exact_sum (dt, op, Negative_zeros, values op)) ops)
    (float_dtypes ~real:false)

(* A case's functions compile to one program. *)
let law_exact_sums cs =
  Compiled.here ();
  Batch.checks (List.map summing cs)

(* Bitcasts

   A compiled bitcast gives eager's bits for every pair of dtypes, a narrower
   dtype splitting each element along a new last axis and a wider one joining
   the last axis's, over operands of random bits in every view, from the start
   of their storage or one element into it, inside a byte for a sub-byte dtype.
   It compiles whole: no call is evaluated. *)

type bitcast_case =
  | Bitcast_case :
      ('v, 's) Nx.dtype * ('w, 'r) Nx.dtype * view * bool * int
      -> bitcast_case

let views = [ Plain; Flipped; Strided; Broadcast; Permuted ]

(* Every pair of dtypes, the views and offsets in turn. *)
let bitcast_examples =
  List.concat_map
    (fun src -> List.map (fun dt -> (src, dt)) Nx.Dtype.all)
    Nx.Dtype.all
  |> List.mapi (fun i (Nx.Dtype.Any src, Nx.Dtype.Any dt) ->
      Bitcast_case (src, dt, List.nth views (i mod 5), i / 5 mod 2 = 1, i))

let pp_bitcast ppf (Bitcast_case (src, dt, v, offset, seed)) =
  Format.fprintf ppf "%a to %a, %a%s, seed %d" Nx.pp_dtype src Nx.pp_dtype dt
    pp_view v
    (if offset then " at an offset" else "")
    seed

let bitcast_cases =
  let open Gen in
  (let* (Nx.Dtype.Any src) = of_list Nx.Dtype.all
   and+ (Nx.Dtype.Any dt) = of_list Nx.Dtype.all in
   let+ view = of_list views
   and+ offset = bool
   and+ seed = int_range 0 1_000_000 in
   Bitcast_case (src, dt, view, offset, seed))
  |> with_pp pp_bitcast

(* A case's operand, of a shape its seed draws: a wider dtype's operand ends in
   the axis it joins. *)
type bitcast_input =
  | Input :
      ('w, 'r) Nx.dtype * int array * ('v, 's, Nx.host) Nx.t
      -> bitcast_input

let bitcast_input (Bitcast_case (src, dt, view, offset, seed)) =
  let st = Random.State.make [| seed |] in
  let bs = Nx.Dtype.bits src and bt = Nx.Dtype.bits dt in
  let dim () = Random.State.int st 4 in
  let s =
    if bt > bs then
      Array.append
        (Array.init (Random.State.int st 3) (fun _ -> dim ()))
        [| bt / bs |]
    else Array.init (Random.State.int st 4) (fun _ -> dim ())
  in
  let prefix = if offset then Offset 1 else Plain in
  let b = base view s in
  let x = random_bits src (base prefix b) st in
  Input (dt, s, viewed view s (viewed prefix b x))

let bitcast_call c =
  let (Input (dt, _, x)) = bitcast_input c in
  Batch.call T.tensor x T.tensor (Nx.bitcast dt) raw

(* [compiled] is [c]'s bitcast compiled, which gives eager's bits. *)
let check_bitcast (Bitcast_case (src, _, view, offset, _) as c) compiled =
  let (Input (dt, s, x)) = bitcast_input c in
  let bs = Nx.Dtype.bits src and bt = Nx.Dtype.bits dt in
  let sub_byte d = Nx.Dtype.bits d < 8 in
  cover "a narrowing" (bt < bs);
  cover "a widening" (bt > bs);
  cover "one width" (bt = bs);
  cover "a sub-byte narrowing" (bt < bs && sub_byte dt);
  cover "a sub-byte widening" (bt > bs && sub_byte src);
  cover "between sub-byte dtypes" (bt <> bs && sub_byte src && sub_byte dt);
  cover "a complex dtype"
    (bt <> bs && (Nx.Dtype.is Complex src || Nx.Dtype.is Complex dt));
  cover "a zero-size operand" (numel s = 0);
  cover "a 0-d operand" (Array.length s = 0);
  cover "a sub-byte operand inside a byte" (offset && bs < 8 && numel s > 0);
  List.iter
    (fun v ->
      cover (Format.asprintf "a %a operand" pp_view v) (view = v && numel s > 1))
    views;
  equal codes_t (raw (Nx.bitcast dt x)) compiled

(* A case's bitcasts compile to one program. *)
let law_bitcast =
  Batch.each bitcast_call (fun c compiled -> check_bitcast c (compiled ()))

(* Right shifts: [Nx.rshift x n], eager and compiled, is [x]'s integer shifted
   [n] bits, arithmetically where signed and logically where unsigned, at every
   integer dtype, for [n] of [0], [1], the width less two (the widest divisor
   a signed shift divides by), less one, the width and others. [x] holds [0],
   [±1], the dtype's least and greatest and random bits. *)

type shift_case = Shift_case : ('v, 's) Nx.dtype * int * int -> shift_case

(* A running sum computes a kernel's lanes apart: each reads the bytes of its
   value by itself. Flipped at an offset, a value's bytes lie in descending
   addresses and straddle the blocks a vector load reads. *)
type running_bitcast =
  | Running_bitcast :
      ('a, 'b) Nx.dtype * ('c, 'd) Nx.dtype * int * int * int
      -> running_bitcast

let running_examples =
  let of_pair (Running_bitcast (src, dt, w, _, _)) =
    List.map (fun a -> Running_bitcast (src, dt, w, a, a)) [ 2; 3; 4 ]
  in
  List.concat_map of_pair
    [
      Running_bitcast (Nx.uint8, Nx.int16, 2, 0, 0);
      Running_bitcast (Nx.int8, Nx.int16, 2, 0, 0);
      Running_bitcast (Nx.uint8, Nx.int32, 4, 0, 0);
      Running_bitcast (Nx.int8, Nx.int32, 4, 0, 0);
      Running_bitcast (Nx.int32, Nx.int64, 2, 0, 0);
      Running_bitcast (Nx.uint32, Nx.int64, 2, 0, 0);
      Running_bitcast (Nx.float32, Nx.int64, 2, 0, 0);
    ]

let pp_running_bitcast ppf (Running_bitcast (src, dt, w, a, seed)) =
  Format.fprintf ppf "%a to %a, width %d, %d values, seed %d" Nx.pp_dtype src
    Nx.pp_dtype dt w a seed

let running_bitcasts =
  let open Gen in
  (let* pair = of_list running_examples in
   let+ a = int_range 2 4 and+ seed = int_range 0 1_000_000 in
   let (Running_bitcast (src, dt, w, _, _)) = pair in
   Running_bitcast (src, dt, w, a, seed))
  |> with_pp pp_running_bitcast

let law_running_bitcast (Running_bitcast (src, dt, w, a, seed)) =
  Compiled.here ();
  let st = Random.State.make [| a; w; seed |] in
  let s = [| a; 1; w |] in
  let x = random_bits src (base (Offset 1) s) st in
  let x = Nx.flip (viewed (Offset 1) s x) in
  let f x = Nx.cumsum ~axis:0 (Nx.bitcast dt x) in
  equal codes_t (raw (f x)) (raw (Rune.jit' f x))

let integer_dtypes =
  List.filter
    (fun (Nx.Dtype.Any d) -> Nx.Dtype.is Signed d || Nx.Dtype.is Unsigned d)
    Nx.Dtype.all

let shift_cases =
  let open Gen in
  (let* (Nx.Dtype.Any dt) = of_list integer_dtypes in
   let w = Nx.Dtype.bits dt in
   let+ n =
     frequency
       [
         (1, constant 0);
         (1, constant 1);
         (1, constant (w - 2));
         (1, constant (w - 1));
         (1, constant w);
         (2, int_range 0 70);
       ]
   and+ seed = int_range 0 1_000_000 in
   Shift_case (dt, n, seed))
  |> with_pp (fun ppf (Shift_case (dt, n, seed)) ->
      Format.fprintf ppf "%a by %d, seed %d" Nx.pp_dtype dt n seed)

(* Each integer dtype at each count the law names, and one past the width. *)
let shift_examples =
  List.concat_map
    (fun (Nx.Dtype.Any dt) ->
      let w = Nx.Dtype.bits dt in
      List.map
        (fun n -> Shift_case (dt, n, 7))
        [ 0; 1; w - 2; w - 1; w; w + 1 ])
    integer_dtypes

(* [dt]'s least and greatest as int64 bit patterns: uint64's greatest is
   [-1]. *)
let extremes_of (type v s) (dt : (v, s) Nx.dtype) =
  let w = Nx.Dtype.bits dt in
  if Nx.Dtype.is Unsigned dt then
    (0L, if w = 64 then -1L else Int64.pred (Int64.shift_left 1L w))
  else
    let least = Int64.shift_left (-1L) (w - 1) in
    (least, Int64.lognot least)

let shift_input (type v s) (dt : (v, s) Nx.dtype) seed : (v, s, Nx.host) Nx.t =
  let st = Random.State.make [| seed |] in
  let least, greatest = extremes_of dt in
  let fixed = [| 0L; 1L; -1L; least; greatest |] in
  let extremes =
    Nx.cast dt (Nx.create Nx.int64 [| Array.length fixed |] fixed)
  in
  Nx.concatenate ~axis:0 [ extremes; random_bits dt [| 11 |] st ]

let ints t = Nx.to_array (Nx.cast Nx.int64 t)

let shift_call (Shift_case (dt, n, seed)) =
  let x = shift_input dt seed in
  Batch.call T.tensor x T.tensor (fun x -> Nx.rshift x n) ints

let law_rshift_with (Shift_case (dt, n, seed)) compiled =
  let w = Nx.Dtype.bits dt in
  cover "no shift" (n = 0);
  cover "a shift of one" (n = 1);
  cover "a shift of the width less two" (n = w - 2);
  cover "a shift of the width less one" (n = w - 1);
  cover "a shift of the width" (n = w);
  cover "past the width" (n > w);
  cover "a signed dtype" (Nx.Dtype.is Signed dt);
  let x = shift_input dt seed in
  let unsigned = Nx.Dtype.is Unsigned dt in
  let shift v =
    if n >= 64 then if unsigned || Int64.compare v 0L >= 0 then 0L else -1L
    else if unsigned then Int64.shift_right_logical v n
    else Int64.shift_right v n
  in
  let expected =
    ints
      (Nx.cast dt
         (Nx.create Nx.int64 (Nx.shape x) (Array.map shift (ints x))))
  in
  let int64s = Testable.array Testable.int64 in
  equal ~msg:"eager" int64s expected (ints (Nx.rshift x n));
  equal ~msg:"jit" int64s expected (compiled ())

(* A case's shifts compile to one program. *)
let law_rshift = Batch.each shift_call law_rshift_with

(* Assemblies on the host

   On the host an assembly compiles to eager's bits ({!Nx.Prim.Assemble}: the
   last piece's element where pieces overlap, the fill where none holds the
   index) at every number of pieces, no call evaluated ({!Assemblies.law}). *)

(* A stack of rows on the host compiles to eager's bits, a [-0.] and a
   signalling NaN among them, at 32, 33 and 256 rows. *)
let test_stack () =
  Compiled.here ();
  let row i =
    Nx.bitcast Nx.float32
      (Nx.create Nx.int32 [| 4 |]
         (Array.init 4 (fun j ->
              if i = 3 && j = 1 then Int32.bits_of_float (-0.)
              else if i = 5 && j = 2 then 0x7f800001l
              else Int32.bits_of_float (sin (Float.of_int ((i * 4) + j))))))
  in
  let f = Rune.jit T.(list tensor @-> returns tensor) Nx.stack in
  List.iter
    (fun p ->
      let rows = List.init p row in
      let before = Rune.evaluations () in
      let y = f rows in
      Compiled.here ();
      equal ~msg:(Printf.sprintf "%d rows compiled" p) int 0
        (Rune.evaluations () - before);
      equal
        ~msg:(Printf.sprintf "%d rows" p)
        codes_t
        (raw (Nx.stack rows))
        (raw y))
    [ 32; 33; 256 ]

(* A scatter into a donated pool of [slots; heads; dim] of the keys of one
   token, [batch; heads; 1; dim], their heads and token axes swapped, gives
   eager's bits, whether the keys are an argument or a rotation's concatenation
   of two halves, at float32 and bfloat16. *)
let test_scatter_in_place () =
  Compiled.here ();
  let check (type b) (dt : (float, b) Nx.dtype) =
    let draw key s = Nx.cast dt (Nx.Rng.uniform ~key:(Nx.Rng.key key) f32 s) in
    let at = Nx.create Nx.int64 [| 1; 1; 1 |] [| 2L |] in
    let tokens k = Nx.reshape [| 1; 2; 8 |] (Nx.swapaxes 1 2 k) in
    let rotated k =
      let half i = Nx.slice [ Nx.A; Nx.A; Nx.A; Nx.R (4 * i, 4 * (i + 1)) ] k in
      tokens (Nx.concatenate ~axis:3 [ Nx.neg (half 1); half 0 ])
    in
    let write value pool k = Nx.scatter ~axis:0 at (value k) pool in
    let k = draw 1 [| 1; 2; 1; 8 |] in
    List.iter
      (fun (name, value) ->
        let jit =
          Rune.jit T.(tensor @-> tensor @-> returns tensor) (write value)
        in
        let pool () = Nx.zeros dt [| 4; 2; 8 |] in
        let msg = Format.asprintf "%s, %a" name Nx.pp_dtype dt in
        equal ~msg bits_t
          (bits (write value (pool ()) k))
          (bits (jit (Nx.donate (pool ())) k)))
      [ ("an argument", tokens); ("a rotation", rotated) ]
  in
  check f32;
  check Nx.bfloat16

(* A concatenation of each row of a [[2; k; 9]] float64 value, doubled, compiles
   on the host to eager's bits at 46, 47 and 100 rows: each piece is a store
   into the result's storage, which the stores share. *)
let test_doubled_rows () =
  Compiled.here ();
  List.iter
    (fun k ->
      let x =
        Nx.create Nx.float64 [| 2; k; 9 |] (Array.init (2 * k * 9) Float.of_int)
      in
      let f x =
        Nx.concatenate ~axis:1
          (List.init k (fun i ->
               Nx.mul_s (Nx.slice [ Nx.A; Nx.R (i, i + 1); Nx.A ] x) 2.))
      in
      let before = Rune.evaluations () in
      let y = Rune.jit' f x in
      Compiled.here ();
      equal ~msg:(Printf.sprintf "%d rows compiled" k) int 0
        (Rune.evaluations () - before);
      equal ~msg:(Printf.sprintf "%d rows" k) codes_t (raw (f x)) (raw y))
    [ 46; 47; 100 ]

(* Two assemblies of the same computed pieces, crossed, as [[a; b]] and
   [[b; a]], compile on the host to eager's bits, each piece correctly
   rounded. *)
let test_crossed () =
  Compiled.here ();
  let x = Nx.create f32 [| 3 |] [| 0.3; -1.1; 0.7 |] in
  let f x =
    let a = Nx.mul_s x 0.25 and b = Nx.add_s x 1. in
    Nx.sub (Nx.stack ~axis:1 [ a; b ]) (Nx.stack ~axis:1 [ b; a ])
  in
  let before = Rune.evaluations () in
  let y = Rune.jit' f x in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before);
  equal codes_t (raw (f x)) (raw y)

(* A loop's step that assembles its carry anew from pieces of it, a roll and
   a set of one element, compiles to eager's bits, in a scan and in an
   iterate: each trip's stores read the carry as the trip began. So does a
   step whose assembly holds a piece no trip changes, the double of a value
   the loop reads, beside one each trip computes. *)
let test_loop_assembly () =
  Compiled.here ();
  let x = Nx.create f32 [| 6 |] [| 1.; -0.; 3.; 4.; 5.; 6. |] in
  let xs = Nx.create f32 [| 4 |] [| 0.5; 0.25; -2.; 8. |] in
  let w = Nx.create f32 [| 2 |] [| -0.; 1.5 |] in
  let rolled c r =
    Nx.set [ Nx.I 0 ] (Nx.add (Nx.get [ 5 ] c) r) (Nx.roll 1 (Nx.mul_s c 2.))
  in
  let joined c r =
    Nx.concatenate ~axis:0
      [ Nx.mul_s w 2.; Nx.add (Nx.mul_s (Nx.slice [ Nx.R (1, 5) ] c) 2.) r ]
  in
  let check name ~at ~above step =
    let scanned x xs =
      fst
        (Rune.scan T.tensor T.tensor T.unit
           (fun c r -> (step c r, ()))
           ~init:x xs)
    in
    let iterated x =
      Rune.iterate' ~max:20
        ~until:(fun c -> Nx.greater_s (Nx.get [ at ] c) above)
        (fun c -> step c (Nx.get [ 1 ] c))
        x
    in
    let before = Rune.evaluations () in
    let y = Rune.jit (pair_fn ()) scanned x xs in
    let z = Rune.jit' iterated x in
    Compiled.here ();
    equal ~msg:(name ^ " compiled") int 0 (Rune.evaluations () - before);
    equal ~msg:(name ^ " scan") codes_t (raw (scanned x xs)) (raw y);
    equal ~msg:(name ^ " iterate") codes_t (raw (iterated x)) (raw z)
  in
  check "rolled" ~at:0 ~above:1000. rolled;
  check "joined" ~at:5 ~above:50. joined

(* Two assemblies whose pieces are of one shape, columns [[3; 3]] of
   [[3; 6]], each with a piece computed from one value at another region, the
   triangles below and above its diagonal, compile to eager's bits, at the top
   level, in a loop's step and from two calls of one function: one kernel of
   both pieces would store them at one region. *)
let test_alike_assemblies () =
  Compiled.here ();
  let value k =
    Nx.create f32 [| 3; 3 |] (Array.init 9 (fun i -> Float.of_int (i + k)))
  in
  let x = value 0 and y = value 10 and z = value 20 in
  let both x y z =
    let lower = Nx.tril ~k:(-1) (Nx.transpose x) in
    let a = Nx.concatenate ~axis:1 [ Nx.neg y; lower ] in
    let b = Nx.concatenate ~axis:1 [ Nx.triu ~k:1 x; z ] in
    Nx.sub a b
  in
  let rows = Nx.stack [ y; z ] in
  let scanned x rows =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c r ->
           let s = both c r (Nx.neg r) in
           (Nx.slice [ Nx.A; Nx.R (0, 3) ] s, ()))
         ~init:x rows)
  in
  (* One assembling function called twice inside a program, its pieces
     crossed: each call is an assembly of its own. *)
  let stacked = Rune.remat T.(list tensor @-> returns tensor) Nx.stack in
  let twice x =
    let a = Nx.mul_s x 0.25 and b = Nx.add_s x 1. in
    Nx.sub (stacked [ a; b ]) (stacked [ b; a ])
  in
  let three = T.(tensor @-> tensor @-> tensor @-> returns tensor) in
  let before = Rune.evaluations () in
  let top = Rune.jit three both x y z in
  let looped = Rune.jit (pair_fn ()) scanned x rows in
  let called = Rune.jit' twice x in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before);
  equal ~msg:"top level" codes_t (raw (both x y z)) (raw top);
  equal ~msg:"loop" codes_t (raw (scanned x rows)) (raw looped);
  equal ~msg:"called twice" codes_t (raw (twice x)) (raw called)

(* Values at several regions

   An assembly may hold one value at several regions, as [concatenate [y; y]]
   does. A value that a loop or a kernel of its own computes, such as a scan's
   rows or a remat's gradient, is computed in the assembly's storage only where
   the assembly is its one reader, at one region; each region gets the value
   either way. *)

type source = Looped | Gradient | Mapped
type form = Joined | Flattened | Stacked | Padded

type repeat_case = {
  wide : bool;  (** Whether the values are float64, else float32. *)
  rows : int;
  width : int;
  pieces : source list;
  form : form;
  returned : bool;  (** Whether the program also returns a piece. *)
  stepped : bool;  (** Whether a loop's step makes the assembly. *)
}

let pp_repeat ppf c =
  let source = function
    | Looped -> "loop"
    | Gradient -> "gradient"
    | Mapped -> "map"
  in
  Format.fprintf ppf "%s [%d; %d], %s of [%s]%s%s"
    (if c.wide then "float64" else "float32")
    c.rows c.width
    (match c.form with
    | Joined -> "concatenation"
    | Flattened -> "concatenation flattened"
    | Stacked -> "stack"
    | Padded -> "concatenation after a pad")
    (String.concat "; " (List.map source c.pieces))
    (if c.returned then ", a piece returned" else "")
    (if c.stepped then ", in a step" else "")

let repeat_cases =
  let open Gen in
  let source = frequency [ (2, constant Looped); (2, constant Gradient) ] in
  let source = frequency [ (4, source); (1, constant Mapped) ] in
  let* wide = bool in
  let* rows = int_range 1 4 in
  let* width = int_range 1 6 in
  let* pieces = list ~size:(int_range 1 4) source in
  let* form = of_list [ Joined; Joined; Flattened; Stacked; Padded ] in
  let+ returned = frequency [ (3, constant false); (1, constant true) ]
  and+ stepped = frequency [ (3, constant false); (1, constant true) ] in
  { wide; rows; width; pieces; form; returned; stepped }

(* The cases that reach each demand of {!law_repeats} in every run. *)
let repeat_examples =
  let case ?(wide = false) ?(rows = 4) ?(width = 4) ?(form = Joined)
      ?(returned = false) ?(stepped = false) pieces =
    { wide; rows; width; pieces; form; returned; stepped }
  in
  [
    [
      case [ Looped; Looped ];
      case [ Gradient; Mapped; Gradient ];
      case ~wide:true ~rows:2 ~width:2 ~returned:true
        [ Looped; Gradient; Looped; Gradient ];
      case ~stepped:true [ Looped; Looped; Gradient; Gradient ];
      case ~form:Stacked [ Gradient; Gradient ];
      case ~form:Flattened [ Looped; Gradient; Looped ];
      case ~form:Padded [ Looped; Looped ];
      case [ Looped; Gradient ];
      case ~rows:3 ~width:5 [ Looped; Looped ];
    ];
  ]

(* A case's program of [dt] over [x]: the assembly, and a piece's value where it
   is returned. [x] is of [[rows; width]], or of [[2; rows; width]] whose rows a
   scan's step assembles. Its eager result's codes and its call. *)
let repeat_call (type s) (dt : (float, s) Nx.dtype) c =
  let looped x =
    snd
      (Rune.scan T.unit T.tensor T.tensor
         (fun () r -> ((), Nx.add r r))
         ~init:() x)
  in
  let squared =
    Rune.remat T.(tensor @-> returns tensor) (fun x -> Nx.mul x x)
  in
  let gradient x = Rune.grad' (fun x -> Nx.sum (squared x)) x in
  let assemble x =
    (* Each source's value once, so that pieces repeat it, flattened by one
       reshape of it where the form flattens. *)
    let view v =
      if c.form = Flattened then Nx.reshape [| c.rows * c.width |] v else v
    in
    let looped = lazy (view (looped x)) in
    let gradient = lazy (view (gradient x)) in
    let value = function
      | Looped -> Lazy.force looped
      | Gradient -> Lazy.force gradient
      | Mapped -> view (Nx.neg x)
    in
    let ps = List.map value c.pieces in
    let y =
      match (c.form, ps) with
      | (Joined | Flattened), ps -> Nx.concatenate ~axis:0 ps
      | Stacked, ps -> Nx.stack ps
      | Padded, p :: ps ->
          Nx.concatenate ~axis:0 (Nx.pad [| (1, 0); (0, 0) |] 0. p :: ps)
      | Padded, [] -> invalid_arg "repeat_call"
    in
    (y, if c.returned then List.hd ps else Nx.zeros_like x)
  in
  let pair = T.(pair tensor tensor) in
  let f x =
    if not c.stepped then assemble x
    else
      snd
        (Rune.scan T.unit T.tensor pair
           (fun () x -> ((), assemble x))
           ~init:() x)
  in
  let s =
    if c.stepped then [| 2; c.rows; c.width |] else [| c.rows; c.width |]
  in
  let n = Array.fold_left ( * ) 1 s in
  let x =
    Nx.create dt s (Array.init n (fun i -> Float.of_int (i mod 7) -. 2.5))
  in
  let read (y, z) = (codes y, codes z) in
  (read (f x), Batch.call T.tensor x pair f read)

(* Each case of [cs] compiles to eager's bits; the cases compile as one
   program. *)
let law_repeats cs =
  Compiled.here ();
  let check c =
    let count s = List.length (List.filter (( = ) s) c.pieces) in
    let twice = count Looped > 1 || count Gradient > 1 in
    (* Each piece's run starts on 16 bytes. *)
    let aligned = c.rows * c.width * (if c.wide then 8 else 4) mod 16 = 0 in
    cover "a loop's rows at two regions" (count Looped > 1);
    cover "a gradient at two regions" (count Gradient > 1);
    cover "a value at two runs on 16 bytes" (twice && aligned && c.form = Joined);
    cover "a value at two runs off 16 bytes"
      (twice && (not aligned) && c.form = Joined);
    cover "a value at one run on 16 bytes"
      (aligned && c.form = Joined
      && List.for_all (fun s -> s = Mapped || count s = 1) c.pieces
      && List.exists (fun s -> s <> Mapped) c.pieces);
    cover "a value at two regions and returned" (twice && c.returned);
    cover "a value at two regions in a step" (twice && c.stepped);
    cover "a view of a value at two regions" (twice && c.form = Flattened);
    cover "a stack of a value twice" (twice && c.form = Stacked);
    cover "a pad and a value twice" (twice && c.form = Padded);
    let eager, call =
      if c.wide then repeat_call Nx.float64 c else repeat_call f32 c
    in
    Batch.check call (fun y ->
        equal ~msg:"the assembly" codes_t (fst eager) (fst (y ()));
        equal ~msg:"the piece" codes_t (snd eager) (snd (y ())))
  in
  Batch.checks (List.map check cs)

(* A stack of 64 rows of sines on one device holds no row beside its result:
   each row's sines are stored into the result as they compute. A call fits a
   budget of its result's bytes above what the device held after a first
   call, and leaves them alone held.
   Summed, the stack is a value the program holds from its first call on, so
   a call fits half the stack's bytes. *)
let test_stack_memory () =
  Compiled.here ();
  let n = 256 and rows = 64 in
  let bytes = 4 * n * rows in
  let xs =
    List.init rows (fun i ->
        Nx.place Memory.On.on (Nx.full f32 [| n |] (Float.of_int i)))
  in
  let sines xs = Nx.stack (List.map Nx.sin xs) in
  let within budget f =
    ignore (f xs);
    let before, result =
      Memory.with_budget [ Memory.device ] ~extra:(Fun.const budget) (fun () ->
          let before = Rig.allocated Memory.device in
          let calls = Rune.evaluations () in
          let result = f xs in
          Compiled.here ();
          equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
          (before, result))
    in
    let held = Memory.settled Memory.device - before in
    ignore (Sys.opaque_identity (f, result));
    held
  in
  let stack = Rune.jit T.(list tensor @-> returns tensor) sines in
  equal ~msg:"the stack held" int bytes (within bytes stack);
  let summed =
    Rune.jit T.(list tensor @-> returns tensor) (fun xs -> Nx.sum (sines xs))
  in
  at_most int ~msg:"the sum held" ~than:(bytes / 2) (within (bytes / 2) summed);
  ignore (Sys.opaque_identity xs)

(* Views that share no element, over their background, are selected in their
   reader's kernel: a pad of an argument, a row set into an argument, two rows
   set into it, an argument beside itself, and a pad of zeros made like an
   argument, a constant converted, each read by a sum, hold no storage of the
   assembly, so a first call fits a budget of less than the argument's bytes
   above what the device held before it. So do 64 columns of four arguments,
   whose sum reads each element once, within less than the assembly's bytes. *)
let test_selection_memory () =
  Compiled.here ();
  let n = 1024 in
  let x = Nx.place Memory.On.on (Nx.full f32 [| n |] 0.5) in
  let m = Nx.place Memory.On.on (Nx.full f32 [| 32; 32 |] 0.25) in
  let v = Nx.place Memory.On.on (Nx.full f32 [| 32 |] 2.) in
  let first budget f =
    ignore (Nx.to_array (f ()));
    Memory.with_budget [ Memory.device ] ~extra:(Fun.const budget) (fun () ->
        let calls = Rune.evaluations () in
        ignore (Sys.opaque_identity (Nx.to_array (f ())));
        Compiled.here ();
        equal ~msg:"compiled" int 0 (Rune.evaluations () - calls))
  in
  first
    ((4 * n) - 1)
    (fun () -> Rune.jit' (fun x -> Nx.sum (Nx.pad [| (0, 3 * n) |] 0. x)) x);
  first
    ((4 * 32 * 32) - 1)
    (fun () ->
      Rune.jit (pair_fn ()) (fun m v -> Nx.sum (Nx.set [ Nx.I 3 ] v m)) m v);
  first
    ((4 * 32 * 32) - 1)
    (fun () ->
      Rune.jit (pair_fn ())
        (fun m v -> Nx.sum (Nx.set [ Nx.I 3 ] v (Nx.set [ Nx.I 7 ] v m)))
        m v);
  first
    ((4 * n) - 1)
    (fun () -> Rune.jit' (fun x -> Nx.sum (Nx.concatenate ~axis:0 [ x; x ])) x);
  first
    ((4 * n) - 1)
    (fun () ->
      let zeros x = Nx.pad [| (0, 3 * n) |] 0. (Nx.zeros_like x) in
      Rune.jit' (fun x -> Nx.sum (zeros x)) x);
  let ms =
    List.init 4 (fun k ->
        Nx.place Memory.On.on (Nx.full f32 [| 32; 32 |] (Float.of_int k)))
  in
  let columns ms =
    let ms = Array.of_list ms in
    let column i = Nx.slice [ A; R (i / 4, (i / 4) + 1) ] ms.(i mod 4) in
    Nx.concatenate ~axis:1 (List.init 64 column)
  in
  first
    ((4 * 32 * 64) - 1)
    (fun () ->
      Rune.jit
        T.(list tensor @-> returns tensor)
        (fun ms -> Nx.sum (columns ms))
        ms)

(* An assembly a scan's step stacks is built in its row of the stacked output: a
   row's sines padded to 1024, and its sines beside the cosines of it padded to
   992, take the bytes of a step that stacks the sines of the row padded to
   1024, a map that holds no storage of its own but the output. *)
let test_stacked_assembly () =
  Compiled.here ();
  let xs = Nx.Rng.normal ~key:(Nx.Rng.key 2) f32 [| 8; 32 |] in
  let stacked step =
    let f xs =
      snd
        (Rune.scan T.tensor T.tensor T.tensor
           (fun c x -> (c, step x))
           ~init:(Nx.scalar f32 0.) xs)
    in
    let on_host (r, _) = Rig.equal r Rig.host in
    snd (List.find on_host (Rune.footprint T.(tensor @-> returns tensor) f xs))
  in
  let map = stacked (fun x -> Nx.sin (Nx.pad [| (0, 992) |] 0. x)) in
  equal ~msg:"a pad" int map
    (stacked (fun x -> Nx.pad [| (0, 992) |] 0. (Nx.sin x)));
  equal ~msg:"two pieces" int map
    (stacked (fun x ->
         Nx.concatenate ~axis:0
           [ Nx.sin x; Nx.cos (Nx.pad [| (0, 960) |] 0. x) ]))

(* [square (c * y)] at each integer width where [c * c] wraps to 0, [c] being
   2^(bits / 2) or the greatest power of two, the least signed value: every
   square is 0, the value eager gives, on a first call and on one that finds the
   kernels compiled. *)
let test_square_wraps () =
  Compiled.here ();
  let ints x =
    Array.to_list (Array.map Int64.to_int (Nx.to_array (Nx.cast Nx.int64 x)))
  in
  let zeros = List.init 8 (fun _ -> 0) in
  let square (Nx.Dtype.Any dt) =
    let bits = Nx.Dtype.bits dt in
    let power k = Int64.shift_left 1L k in
    List.map
      (fun c ->
        let name = Format.asprintf "%a times %Ld" Nx.pp_dtype dt c in
        let y = Nx.cast dt (Nx.arange Nx.int64 0 8 1) in
        let f y = Nx.square (Nx.mul (Nx.cast dt (Nx.scalar Nx.int64 c)) y) in
        equal ~msg:(name ^ ", eagerly") (list int) zeros (ints (f y));
        (name, Batch.call T.tensor y T.tensor f ints))
      [ power (bits / 2); power (bits - 1) ]
  in
  let direct (type s) name (dt : (int32, s) Nx.dtype) c =
    let y = Nx.arange dt 0 8 1 in
    ( name,
      Batch.call T.tensor y T.tensor
        (fun y -> Nx.square (Nx.mul (Nx.scalar dt c) y))
        ints )
  in
  let cases =
    List.concat_map square
      Nx.Dtype.
        [
          Any Nx.int8;
          Any Nx.int16;
          Any Nx.int32;
          Any Nx.int64;
          Any Nx.uint8;
          Any Nx.uint16;
          Any Nx.uint32;
          Any Nx.uint64;
        ]
    @ [
        direct "int32 65536" Nx.int32 65536l;
        direct "int32 min_int" Nx.int32 Int32.min_int;
        direct "uint32 65536" Nx.uint32 65536l;
        direct "uint32 2^31" Nx.uint32 Int32.min_int;
      ]
  in
  let names, calls = List.split cases in
  for _ = 1 to 2 do
    List.iter2
      (fun msg y -> equal ~msg (list int) zeros y)
      names (Batch.run calls)
  done

(* Each nx.quant format's decode compiles whole and gives eager's values. *)
let test_quant_decodes () =
  Compiled.here ();
  let st = Random.State.make [| 7 |] in
  let bytes s =
    Nx.create Nx.uint8 s
      (Array.init (numel s) (fun _ -> Random.State.int st 256))
  in
  let n = 3 and k = 256 in
  let blocks name make (values, size) =
    let b = bytes [| n; k / values * size |] in
    let decode b = Nx_quant.dequant f32 (make b) in
    ((name, bits (decode b)), Batch.call T.tensor b T.tensor decode bits)
  in
  let codes = bytes [| n; k / 2 |] and scales = bytes [| n; k / 32 |] in
  let decode (scales, codes) =
    Nx_quant.dequant f32 (Nx_quant.mxfp4 ~scales codes)
  in
  let mxfp4 =
    ( ("mxfp4", bits (decode (scales, codes))),
      Batch.call T.(pair tensor tensor) (scales, codes) T.tensor decode bits )
  in
  let expected, calls =
    List.split
      [
        blocks "q8_0" (Nx_quant.blocks Q8_0) (32, 34);
        blocks "q4_k" (Nx_quant.blocks Q4_K) (256, 144);
        blocks "q6_k" (Nx_quant.blocks Q6_K) (256, 210);
        blocks "iq4_nl" (Nx_quant.blocks Iq4_nl) (32, 18);
        blocks "mxfp4_blocks" (Nx_quant.blocks Mxfp4_blocks) (32, 17);
        mxfp4;
      ]
  in
  List.iter2
    (fun (msg, eager) y -> equal ~msg bits_t eager y)
    expected (Batch.run calls)

(* A complex product takes no block scale, so a packed matrix enters it decoded.
   Scales of one and small whole entries make every sum exact, whatever its
   order. *)
let test_complex_quants () =
  Compiled.here ();
  let n = 3 and k = 64 in
  let q8_0 =
    (* A block's float16 scale, 0x3C00 for 1, then its 32 int8 values. *)
    Nx.init Nx.uint8
      [| n; k / 32 * 34 |]
      (fun i ->
        match i.(1) mod 34 with
        | 0 -> 0x00
        | 1 -> 0x3C
        | j -> ((i.(0) * 5) + j) mod 7)
  in
  let codes =
    Nx.init Nx.uint8 [| n; k / 2 |] (fun i -> (i.(0) + i.(1)) * 37 land 255)
  in
  let scales = Nx.full Nx.uint8 [| n; k / 32 |] 127 in
  let x =
    Nx.init Nx.complex64 [| 2; k |] (fun i ->
        {
          Complex.re = float_of_int (i.(0) - (i.(1) mod 3));
          im = float_of_int (i.(1) mod 5);
        })
  in
  let pattern = Nx.Pattern.v "r i, o i -> r o | i" in
  let check msg make b =
    let read y = (bits (Nx.real f32 y), bits (Nx.imag f32 y)) in
    let product b =
      Nx.contract Nx.complex64 pattern x (Nx_quant.matrix f32 (make b))
    in
    let want =
      Nx.contract Nx.complex64 pattern x (Nx_quant.dequant f32 (make b))
    in
    equal ~msg (pair bits_t bits_t) (read want)
      (read (Rune.jit T.(tensor @-> returns tensor) product b))
  in
  check "q8_0" (Nx_quant.blocks Q8_0) q8_0;
  check "mxfp4" (Nx_quant.mxfp4 ~scales) codes

(* Exact unary functions *)

type unary = {
  name : string;
  f : 's 'd. (float, 's, 'd) Nx.t -> (float, 's, 'd) Nx.t;
}

let unaries =
  [
    { name = "exp"; f = Nx.exp };
    { name = "log"; f = Nx.log };
    { name = "sin"; f = Nx.sin };
    { name = "cos"; f = Nx.cos };
    { name = "tan"; f = Nx.tan };
    { name = "asin"; f = Nx.asin };
    { name = "acos"; f = Nx.acos };
    { name = "atan"; f = Nx.atan };
    { name = "sinh"; f = Nx.sinh };
    { name = "cosh"; f = Nx.cosh };
    { name = "tanh"; f = Nx.tanh };
    { name = "expm1"; f = Nx.expm1 };
    { name = "log1p"; f = Nx.log1p };
    { name = "erf"; f = Nx.erf };
  ]

type unary_case =
  | Unary_case :
      (float, 's) Nx.dtype * unary * int array * Operand.t
      -> unary_case

let unary_cases =
  let open Gen in
  (let* s = shape in
   let* u = of_list unaries and+ x = draw s in
   let+ wide = bool in
   if wide then Unary_case (f64, u, s, x) else Unary_case (f32, u, s, x))
  |> with_pp (fun ppf (Unary_case (dt, u, s, x)) ->
      Format.fprintf ppf "%s at %a %a, x %a" u.name Nx.pp_dtype dt pp_shape s
        pp_view x.view)

let unary (Unary_case (dt, u, s, xo)) =
  let x = make dt s xo in
  cover "float64" (Nx.Dtype.equal dt f64);
  cover "a view operand" (xo.view <> Plain);
  cover "a NaN, an infinity or a zero"
    (Array.exists
       (fun x -> (not (Float.is_finite x)) || x = 0.)
       (Nx.to_array x));
  checking bits_t (Value (bits (u.f x))) T.tensor x bits u.f

(* A case draws eight functions, which compile to one program. *)
let law_unary cs =
  Compiled.here ();
  Batch.checks (List.map unary cs)

(* Exercise every function on both signs of zero and infinity, and on NaN. *)
let test_specials () =
  Compiled.here ();
  let specials = [| 0.; -0.; Float.infinity; Float.neg_infinity; Float.nan |] in
  let at (type s) (dt : (float, s) Nx.dtype) u =
    let x = Nx.create dt [| 5 |] specials in
    let msg = Format.asprintf "%s at %a" u.name Nx.pp_dtype dt in
    ((msg, bits (u.f x)), Batch.call T.tensor x T.tensor u.f bits)
  in
  let checks, calls =
    List.split (List.concat_map (fun u -> [ at f32 u; at f64 u ]) unaries)
  in
  List.iter2
    (fun (msg, eager) y -> equal ~msg bits_t eager y)
    checks (Batch.run calls)

(* Nx.roundeven is exact: compiled, it gives eager's bits at halves and their
   neighbours, at the least float whose neighbours are integers and beside it,
   at the special values and over drawn bits. *)
let test_roundeven () =
  Compiled.here ();
  let rng = Random.State.make [| 7 |] in
  let at (type s) (dt : (float, s) Nx.dtype) =
    let wide = Nx.Dtype.equal dt f64 in
    let step x d =
      if wide then
        Int64.float_of_bits (Int64.add (Int64.bits_of_float x) (Int64.of_int d))
      else
        Int32.float_of_bits (Int32.add (Int32.bits_of_float x) (Int32.of_int d))
    in
    let big = if wide then 0x1p52 else 0x1p23 in
    let points =
      List.init 64 (fun i -> Float.of_int (i - 32) +. 0.5)
      @ [ 0.5; big -. 0.5; big; 0x1p-149; Float.max_float; Float.infinity ]
    in
    let around = List.concat_map (fun x -> [ step x (-1); x; step x 1 ]) in
    let drawn =
      List.init 256 (fun _ ->
          if wide then Int64.float_of_bits (Random.State.bits64 rng)
          else Int32.float_of_bits (Random.State.bits32 rng))
    in
    let xs = around points @ [ 0.; Float.nan ] @ drawn in
    let xs = Array.of_list (xs @ List.map Float.neg xs) in
    let x = Nx.create dt [| Array.length xs |] xs in
    let msg = Format.asprintf "%a" Nx.pp_dtype dt in
    let y = compiled (fun () -> bits (Rune.jit' Nx.roundeven x)) in
    equal ~msg (outcome_t bits_t) (Value (bits (Nx.roundeven x))) y
  in
  at f32;
  at f64

(* A cast to an 8-bit float compiles to eager's bits at its format's bounds
   (Nx.cast): its greatest finite value, the tie past it, the floats either
   side of the tie, the first value past it, the infinities and NaN, of both
   signs, from float32 and from float64. Past its greatest finite value
   float8_e5m2 gives an infinity and float8_e4m3fn saturates to 448, an
   infinity included. *)
let fp8_bounds =
  let e4m3 = [ 448.; 464. -. 0x1p-15; 464.; 464. +. 0x1p-15; 480. ] in
  let e5m2 = [ 57344.; 61440. -. 0x1p-8; 61440.; 61440. +. 0x1p-8; 65536. ] in
  let xs = e4m3 @ e5m2 @ [ 1e39; Float.infinity; Float.nan ] in
  xs @ List.map Float.neg xs

let test_fp8_bounds () =
  Compiled.here ();
  let at (type s t) (src : (float, s) Nx.dtype) (dt : (float, t) Nx.dtype) =
    let n = List.length fp8_bounds in
    let x = Nx.create src [| n |] (Array.of_list fp8_bounds) in
    let f x = Nx.cast f64 (Nx.cast dt x) in
    let msg = Format.asprintf "%a to %a" Nx.pp_dtype src Nx.pp_dtype dt in
    let y = compiled (fun () -> bits (Rune.jit' f x)) in
    equal ~msg (outcome_t bits_t) (Value (bits (f x))) y
  in
  at f32 Nx.float8_e4m3fn;
  at f64 Nx.float8_e4m3fn;
  at f32 Nx.float8_e5m2;
  at f64 Nx.float8_e5m2

(* Nx.nan_to_num compiles to eager's bits at every dtype, by its defaults and by
   values given: it selects among its operand and constants, which rune.mli
   states exact. *)
type nan_case =
  | Nan_case :
      ('v, 's) Nx.dtype
      * int array
      * Operand.t
      * (float * float option * float option)
      -> nan_case

let nan_cases =
  let open Gen in
  (let* s = shape in
   let* x = draw s in
   let* fills =
     triple
       (of_list [ 0.; -1.5; 1e300 ])
       (option (of_list [ 2.; -0. ]))
       (option (of_list [ -7.; 1e300 ]))
   in
   let+ (Nx.Dtype.Any dt) = of_list Nx.Dtype.all in
   Nan_case (dt, s, x, fills))
  |> with_pp (fun ppf (Nan_case (dt, s, x, (nan, _, _))) ->
      Format.fprintf ppf "%a %a, x %a, nan %h" Nx.pp_dtype dt pp_shape s pp_view
        x.view nan)

let nan_to_num (Nan_case (dt, s, xo, (nan, posinf, neginf))) =
  let x = make dt s xo in
  let f x = Nx.nan_to_num ~nan ?posinf ?neginf x in
  let eager = outcome (fun () -> codes (f x)) in
  checking codes_t eager T.tensor x codes f

(* A case draws eight functions, which compile to one program. *)
let law_nan_to_num cs =
  Compiled.here ();
  Batch.checks (List.map nan_to_num cs)

(* Nx.log10, compiled on the host, gives eager's bits at the points of nx's
   golden and at each power of ten the dtype holds exactly. *)
let test_log10 () =
  Compiled.here ();
  let at (type s) (dt : (float, s) Nx.dtype) most =
    let xs =
      List.map
        (fun (r : Nx_support.row) -> r.args.(0))
        (Nx_support.golden "log10" dt)
    in
    let powers =
      List.init (most + 1) (fun k -> float_of_string (Printf.sprintf "1e%d" k))
    in
    let xs = Array.of_list (xs @ powers) in
    let x = Nx.create dt [| Array.length xs |] xs in
    let msg = Format.asprintf "%a" Nx.pp_dtype dt in
    let y = compiled (fun () -> bits (Rune.jit' Nx.log10 x)) in
    equal ~msg (outcome_t bits_t) (Value (bits (Nx.log10 x))) y
  in
  at f32 10;
  at f64 22

(* Nx.log and Nx.asinh, compiled on the host, give eager's bits at positive
   float32 subnormals, values near [1.], [e^-3] rounded, whose exact log lies
   0.13 ulp below [-3.], and values from [2^28], where asinh changes form,
   asinh also at each value negated: so they keep the float32 accuracy
   nx.mli states for each. *)
let e_minus_3 = 0x3d4bed86l

let float32_edges =
  let open Gen in
  let positive =
    frequency
      [
        (1, int32_range 1l 0x007f_ffffl);
        (1, int32_range 0x3f7f_0000l 0x3f81_0000l);
        (1, int32_range (Int32.sub e_minus_3 4l) (Int32.add e_minus_3 4l));
        (1, int32_range 0x4d80_0000l 0x7f7f_ffffl);
        (2, int32_range 1l 0x7f7f_ffffl);
      ]
  in
  let+ bits = array ~size:(constant 64) positive in
  Array.map Int32.float_of_bits bits

let law_log_asinh xs =
  Compiled.here ();
  let has p = Array.exists p xs in
  cover "a subnormal" (has (fun x -> x < 0x1p-126));
  cover "near 1" (has (fun x -> Float.abs (x -. 1.) < 0x1p-7));
  cover "e^-3 rounded" (has (fun x -> x = Int32.float_of_bits e_minus_3));
  cover "from 2^28" (has (fun x -> x >= 0x1p28));
  let positive = v xs in
  let signed = v (Array.append xs (Array.map Float.neg xs)) in
  List.iter
    (fun (msg, f, x) ->
      let y = compiled (fun () -> bits (Rune.jit' f x)) in
      equal ~msg (outcome_t bits_t) (Value (bits (f x))) y)
    [ ("log", Nx.log, positive); ("asinh", Nx.asinh, signed) ]

(* [Nx.where (Nx.less m c) m c] of [m = Nx.minimum c x] is [c] where [m] ties
   with [c] or is NaN, and [m] elsewhere: [0.] at [x = -0.] and [c = 0.], and
   [1.] at a NaN and [c = 1.]. *)
let test_nested_minimum () =
  Compiled.here ();
  let xs = [| -0.; 0.; Float.nan; -1.; 1.; 2. |] in
  let at (type s) (dt : (float, s) Nx.dtype) c =
    let f x =
      let c = Nx.scalar_like x c in
      let m = Nx.minimum c x in
      Nx.where (Nx.less m c) m c
    in
    let x = Nx.create dt [| Array.length xs |] xs in
    let msg = Format.asprintf "%a at %g" Nx.pp_dtype dt c in
    ((msg, bits (f x)), Batch.call T.tensor x T.tensor f bits)
  in
  let expected, calls =
    List.split
      (List.concat_map
         (fun c -> [ at Nx.float16 c; at Nx.bfloat16 c; at f32 c; at f64 c ])
         [ 0.; 1. ])
  in
  List.iter2
    (fun (msg, eager) y -> equal ~msg bits_t eager y)
    expected (Batch.run calls)

(* [Nx.where (Nx.less a b) t f], [a] and [b] the operand [x] and a zero [c] in
   either order and [t] and [f] the two in either order, is [t] where the
   comparison holds and [f] elsewhere, a zero of each sign included: [x] at [x
   = -0.] for [where (less 0. x) 0. x]. The selection is widened to float64,
   or selects between [x] and [c] converted to float64, or to float32 from
   float64, in a scalar kernel, over [odd] elements, which a kernel's loop
   computes one at a time, and over [lanes], which it computes as vectors. *)
type zero_selection = {
  zero_first : bool;
  value_first : bool;
  converted_arms : bool;
}

let zero_selections =
  let bools = [ true; false ] in
  let forms =
    List.concat_map
      (fun zero_first ->
        List.concat_map
          (fun value_first ->
            List.map
              (fun converted_arms ->
                { zero_first; value_first; converted_arms })
              bools)
          bools)
      bools
  in
  let at dt c = List.map (fun f -> (dt, c, f)) forms in
  List.concat_map
    (fun dt -> at dt 0. @ at dt (-0.))
    [ Nx.Dtype.Any Nx.float16; Any Nx.bfloat16; Any f32; Any f64 ]

let pp_zero_selection ppf (Nx.Dtype.Any dt, c, f) =
  let cmp = if f.zero_first then "c < x" else "x < c" in
  let arms = if f.value_first then "x c" else "c x" in
  let wide = if f.converted_arms then "arms converted" else "widened" in
  Format.fprintf ppf "%a, c = %h, where (%s) %s, %s" Nx.pp_dtype dt c cmp arms
    wide

let odd = 67
let lanes = 64

(* Each [x] at each shape: a scalar, [odd] elements and [lanes]. *)
let zero_points =
  List.concat_map
    (fun x -> List.map (fun s -> (x, s)) [ [||]; [| odd |]; [| lanes |] ])
    [ -0.; 0.; Float.nan; -1.; 1. ]

let zero_call (type s) (dt : (float, s) Nx.dtype) c f =
  let g x =
    let c = Nx.scalar_like x c in
    let holds = if f.zero_first then Nx.less c x else Nx.less x c in
    let pick x c =
      if f.value_first then Nx.where holds x c else Nx.where holds c x
    in
    if not f.converted_arms then Nx.cast f64 (pick x c)
    else if Nx.Dtype.equal dt f64 then
      Nx.cast f64 (pick (Nx.cast f32 x) (Nx.cast f32 c))
    else pick (Nx.cast f64 x) (Nx.cast f64 c)
  in
  let xs = List.map (fun (x, s) -> Nx.full dt s x) zero_points in
  Batch.call T.(list tensor) xs T.(list tensor) (List.map g) (List.map bits)

let zero_selection (Nx.Dtype.Any dt, c, f) =
  match Nx.Dtype.kind dt with Float -> zero_call dt c f | _ -> assert false

(* The rows compile eight to a program. *)
let zero_selections = Batch.table ~per:8 zero_selection zero_selections

let test_zero_selection ((_, c, f), compiled) =
  Compiled.here ();
  let select x =
    let holds = if f.zero_first then c < x else x < c in
    if holds = f.value_first then x else c
  in
  List.iter2
    (fun (x, s) y ->
      let msg = Format.asprintf "at %h, %a" x pp_shape s in
      equal ~msg bits_t (bits (Nx.full f64 s (select x))) y)
    zero_points (compiled ())

(* A sum of [n] terms is within [γ(β(n)) Σ|x|] of the exact one, eagerly and
   compiled, with [β(n) = ⌈5 min(n, 256) / 4⌉ + ⌈n / 128⌉], the kernel
   contract's bound, so the two are within twice that of each other. A sum
   whose terms are not all finite is the same special value in both. *)
let gamma ~wide k =
  let u = if wide then Float.ldexp 1. (-53) else Float.ldexp 1. (-24) in
  let k = Float.of_int k in
  k *. u /. (1. -. (k *. u))

let ceil_div a b = (a + b - 1) / b
let beta n = ceil_div (5 * min n 256) 4 + ceil_div n 128

(* Finite terms whose magnitudes overflow are compared at [scale], where they do
   not. Where the finite terms' magnitudes pass the width's greatest float, a
   partial sum may overflow in one order and not in another, so either side may
   be an infinity or NaN: the bound holds where no partial sum overflows. *)
let scale = Float.ldexp 1. (-11)

let sums_within ~wide ~terms ~magnitudes ~scaled ~finite =
  let floats =
    Format.pp_print_list ~pp_sep:Format.pp_print_space (fun ppf x ->
        Format.fprintf ppf "%h" x)
  in
  let greatest =
    if wide then Float.max_float else Int32.float_of_bits 0x7f7fffffl
  in
  let close i x y =
    let m = magnitudes.(i) and ms = scaled.(i) in
    let g = 2. *. gamma ~wide (beta terms) in
    let special x = not (Float.is_finite x) in
    if finite.(i) > greatest && (special x || special y) then true
    else if Float.is_nan x || Float.is_nan y then
      Float.is_nan x && Float.is_nan y
    else if x = y then true
    else if Float.is_finite m && Float.is_finite x then
      Float.abs (x -. y) <= g *. m
    else if Float.is_finite ms then
      Float.abs ((x *. scale) -. (y *. scale)) <= g *. ms
    else x = y
  in
  Testable.make
    ~pp:(fun ppf a -> floats ppf (Array.to_list a))
    ~equal:(fun a b ->
      Array.length a = Array.length b
      && Array.for_all Fun.id (Array.mapi (fun i x -> close i x b.(i)) a))

type sum_case =
  | Sum_case : (float, 's) Nx.dtype * int array * int * Operand.t -> sum_case

let sum_cases =
  let open Gen in
  (let* s = shape in
   let s = if Array.length s = 0 then [| 3 |] else s in
   let* axis = int_range 0 (Array.length s - 1) and+ x = draw s in
   let+ wide = bool in
   if wide then Sum_case (f64, s, axis, x) else Sum_case (f32, s, axis, x))
  |> with_pp (fun ppf (Sum_case (dt, s, a, x)) ->
      Format.fprintf ppf "sum~%d at %a %a, x %a %a" a Nx.pp_dtype dt pp_shape s
        pp_view x.view
        (Format.pp_print_array ~pp_sep:Format.pp_print_space pp_value)
        x.values)

let sum_check (Sum_case (dt, s, axis, xo)) =
  let x = make dt s xo in
  let wide = Nx.Dtype.equal dt f64 in
  cover "float64" wide;
  cover "over 2 terms" (s.(axis) > 2);
  let sum x = Nx.sum ~axes:[ axis ] x in
  let wide_abs = Nx.abs (Nx.cast f64 x) in
  let magnitudes = Nx.to_array (sum wide_abs) in
  let scaled = Nx.to_array (sum (Nx.mul wide_abs (Nx.scalar f64 scale))) in
  let finite =
    Nx.to_array
      (sum (Nx.where (Nx.isfinite wide_abs) wide_abs (Nx.zeros_like wide_abs)))
  in
  cover "an axis of no term" (s.(axis) = 0);
  cover "an axis of one term" (s.(axis) = 1);
  let eager = Value (Nx.to_array (sum x)) in
  let within = sums_within ~wide ~terms:s.(axis) ~magnitudes ~scaled ~finite in
  Batch.check (Batch.call T.tensor x T.tensor sum Nx.to_array) (fun y ->
      equal (outcome_t within) eager (outcome y))

(* A case draws eight sums, which compile to one program. *)
let law_sum cs =
  Compiled.here ();
  Batch.checks (List.map sum_check cs)

(* Sums over an axis of no term, at each width: a draw's axis has none about one
   time in ten, which the law's 104 draws all miss about once in 70 000 runs. *)
let sum_examples =
  [
    Sum_case (f32, [| 0; 3 |], 0, { view = Plain; values = [||] });
    Sum_case (f64, [| 2; 0 |], 1, { view = Plain; values = [||] });
  ]

(* Long sums. Terms that a single running sum loses half an ulp of each: [1],
   then, at every fourth position, [1.5] ulps of [1], so that each trip's chunk
   of four adds [1.5] ulps to a running sum near [1], which rounds to [2]. Over
   [n] terms one running sum errs by [n / 8] ulps, past [γ(β(n)) Σ|x|] for [n =
   16384]; sums of blocks of 256 from [+0] err by at most [32] ulps in the first
   block and an ulp a block after it. *)
let stagnating n =
  Array.init n (fun i ->
      if i = 0 then 1.
      else if i mod 4 = 0 then 1.5 *. Float.ldexp 1. (-23)
      else 0.)

let blocked_within ~msg ~n y exact magnitude =
  let bound = gamma ~wide:false (beta n) *. magnitude in
  less ~msg float_exact ~than:bound (Float.abs (y -. exact))

(* A compiled float32 sum of 16384 terms is within the blocked bound of its
   exact value, float64's sum of the same terms. *)
let test_long_sum () =
  Compiled.here ();
  let n = 16384 in
  let t = stagnating n in
  let x = Nx.init f32 [| n; 2 |] (fun i -> t.(i.(0))) in
  let y = Nx.to_array (Rune.jit' (fun x -> Nx.sum ~axes:[ 0 ] x) x) in
  let exact = Array.fold_left ( +. ) 0. t in
  Array.iter (fun y -> blocked_within ~msg:"sum" ~n y exact exact) y

(* A compiled weight gradient, [xᵀ dy] of 64 × 64 over 16384 rows, is within
   the blocked bound of each output's exact value, and has the same bits on a
   second run. *)
let test_long_contraction () =
  Compiled.here ();
  let n = 16384 and c = 64 in
  let t = stagnating n in
  let x = Nx.init f32 [| n; c |] (fun i -> t.(i.(0))) in
  let dy = Nx.ones f32 [| n; c |] in
  let p = Nx.Pattern.v "n i, n o -> i o | n" in
  let f = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) (fun x dy ->
      Nx.contract f32 p x dy)
  in
  let y = Nx.to_array (f x dy) in
  let exact = Array.fold_left ( +. ) 0. t in
  Array.iter (fun y -> blocked_within ~msg:"output" ~n y exact exact) y;
  let bits a = Array.map Int64.bits_of_float a in
  equal ~msg:"a second run" (array int64) (bits y) (bits (Nx.to_array (f x dy)))

(* Reads and draws *)

let test_read () =
  invalid ~sub:"Nx.item: the value is traced by Rune.jit" (fun () ->
      Rune.jit' (fun x -> Nx.scalar f32 (Nx.item [ 0 ] x)) (v [| 1. |]));
  (* A value that depends on no argument is staged too. *)
  let c = v [| 2. |] in
  invalid ~sub:"traced by Rune.jit" (fun () ->
      Rune.jit'
        (fun x -> Nx.add x (Nx.scalar f32 (Nx.item [ 0 ] (Nx.mul c c))))
        c)

let test_keyless () =
  invalid ~sub:"no key inside Rune.jit" (fun () ->
      Rune.jit'
        (fun x -> Nx.add x (Nx.Rng.uniform f32 [| 2 |]))
        (v [| 1.; 2. |]));
  (* A scope around the call does not reach the compiled function. *)
  invalid ~sub:"no key inside Rune.jit" (fun () ->
      Nx.Rng.with_key (Nx.Rng.key 5) (fun () ->
          Rune.jit'
            (fun x -> Nx.add x (Nx.Rng.uniform f32 [| 2 |]))
            (v [| 3.; 4. |])))

(* A scope at the compiled function's key argument: random compositions of
   exact keyless draws, a uniform added or scaling, an integer added, a
   bernoulli selection, draw the bits the same function draws eagerly in a
   scope at the key's value. *)
type scope_draw = Added | Scaling | Integer | Selected

let scope_draws =
  Gen.list ~size:(Gen.int_range 0 3)
    (Gen.of_list
       ~pp:(fun ppf d ->
         Format.pp_print_string ppf
           (match d with
           | Added -> "added"
           | Scaling -> "scaling"
           | Integer -> "integer"
           | Selected -> "selected"))
       [ Added; Scaling; Integer; Selected ])

let scope_shapes = Gen.of_list ~pp:pp_shape [ [||]; [| 0 |]; [| 2; 3 |] ]

let scoped_draws draws x =
  let s = Nx.shape x in
  List.fold_left
    (fun x -> function
      | Added -> Nx.add x (Nx.Rng.uniform f32 s)
      | Scaling -> Nx.mul x (Nx.Rng.uniform f32 s)
      | Integer ->
          let low = Nx.full Nx.int32 s (-3l) and high = Nx.full Nx.int32 s 4l in
          Nx.add x (Nx.cast f32 (Nx.Rng.randint ~low high))
      | Selected -> Nx.where (Nx.Rng.bernoulli (Nx.full f32 s 0.5)) x (Nx.neg x))
    x draws

let scoped (seed, draws, s) =
  cover "no draw" (draws = []);
  cover "several draws" (List.length draws > 1);
  cover "a zero-size draw" (draws <> [] && Array.mem 0 s);
  let k = Nx.Rng.key seed and x = Nx.full f32 s 1.5 in
  let f (k, x) = Nx.Rng.with_key k (fun () -> scoped_draws draws x) in
  let eager = outcome (fun () -> bits (f (k, x))) in
  checking bits_t eager T.(pair Nx.Rng.ptree tensor) (k, x) bits f

(* A case draws eight functions, which compile to one program. *)
let law_scoped cs =
  Compiled.here ();
  Batch.checks (List.map scoped cs)

(* A key that depends on no argument draws the same values on every call, the
   eager draw's: a uniform draw is exact. *)
let test_constant_key () =
  Compiled.here ();
  let f x = Nx.add x (Nx.Rng.uniform ~key:(Nx.Rng.key 7) f32 [| 3 |]) in
  let x = v [| 0.; 1.; 2. |] in
  let g = Rune.jit' f in
  let a = bits (g x) and b = bits (g x) in
  equal bits_t (bits (f x)) a;
  equal bits_t a b

(* A key argument, described by [Nx.Rng.ptree], draws eager's values: keys of
   one shape share a program whatever their words, and a batch of keys has its
   own. *)
let law_key_argument (s, s') =
  Compiled.here ();
  let traces = ref 0 in
  let draw k = Nx.Rng.uniform ~key:k f32 [| 3 |] in
  let g =
    Rune.jit
      T.(Nx.Rng.ptree @-> returns tensor)
      (fun k ->
        incr traces;
        draw k)
  in
  let k = Nx.Rng.key s and k' = Nx.Rng.key s' in
  let batch = Nx.Rng.split_batch ~n:2 k in
  equal ~msg:"a key" bits_t (bits (draw k)) (bits (g k));
  equal ~msg:"another key" bits_t (bits (draw k')) (bits (g k'));
  equal ~msg:"one program for one shape" int 1 !traces;
  equal ~msg:"a batch" bits_t (bits (draw batch)) (bits (g batch));
  equal ~msg:"a batch's own program" int 2 !traces

(* [Nx.Rng.permute]'s epoch order, a key per position, compiled from a key
   argument and 16 positions from [first] that cross an epoch, gives eager's
   images, and so does one key. A program has [6 ⌈log2 n⌉] rounds and compiles
   in time linear in them, about 9 s at the 192 an [n] past int32 takes:
   positions past int32 cross epochs of 10 instead, whose program is the one
   [first = 7] compiled. *)
let law_permute (n, first) =
  Compiled.here ();
  let k = Nx.Rng.key n and n' = Int64.of_int n in
  let p = Nx.arange Nx.int64 first (first + 16) 1 in
  let example key p =
    let epoch = Nx.Rng.fold_in_tensor key (Nx.div_s p n') in
    Nx.Rng.permute ~key:epoch ~n (Nx.mod_s p n')
  in
  let one key p = Nx.Rng.permute ~key ~n (Nx.mod_s p n') in
  let signature = T.(Nx.Rng.ptree @-> tensor @-> returns tensor) in
  List.iter
    (fun (msg, f) ->
      let g = Rune.jit signature f in
      equal ~msg (outcome_t (array int64))
        (outcome (fun () -> Nx.to_array (f k p)))
        (compiled (fun () -> Nx.to_array (g k p))))
    [ ("epochs", example); ("one key", one) ]

(* A window of 4 elements from [first] of an int64 arange of [n] elements,
   created in the program, compiles to [first + i]: past int32 and uint32, the
   window's start, its indices and its values are computed in 64 bits. The
   program holds the window alone, the arange taking no memory, which the
   footprint states before the call runs. *)
let law_long_window (n, first) =
  Compiled.here ();
  let f x =
    Nx.add x (Nx.slice [ Nx.R (first, first + 4) ] (Nx.arange Nx.int64 0 n 1))
  in
  let x = Nx.zeros Nx.int64 [| 4 |] in
  let on_host (r, _) = Rig.equal r Rig.host in
  let bytes =
    snd (List.find on_host (Rune.footprint T.(tensor @-> returns tensor) f x))
  in
  at_most ~msg:"the bytes the first call allocates" int
    ~than:(Rig.allocation Rig.host 32)
    bytes;
  equal (array int64)
    (Array.init 4 (fun i -> Int64.of_int (first + i)))
    (Nx.to_array (Rune.jit' f x))

(* Captured values are read as they are when the program is traced: a later call
   of the same key does not see what the closure would read now. *)
let test_captures () =
  Compiled.here ();
  let r = ref 1. in
  let g = Rune.jit' (fun x -> Nx.add x (Nx.scalar f32 !r)) in
  let x = v [| 1.; -0. |] in
  ignore (g x);
  r := 5.;
  equal bits_t (bits (v [| 2.; 1. |])) (bits (g x));
  equal ~msg:"a new key reads the closure again" bits_t
    (bits (v [| 6.; 5.; 5. |]))
    (bits (g (v [| 1.; -0.; 0. |])))

(* Two views of one capture: a scatter's positions are a slice of a captured
   array, and another slice of it, overlapping or not, is a second result. The
   call compiles and gives eager's values, the capture int64 or int32 cast to
   int64, the second slice as captured or cast. *)
type sliced_case =
  | Sliced : {
      dt : (float, 's) Nx.dtype;
      combine : Nx.combine;
      pos : int64 array; (* The capture. *)
      width : int; (* The target is [k; width]. *)
      scattered : int * int; (* The positions' range of [pos]. *)
      other : int * int; (* The second result's range of [pos]. *)
      updates : float array; (* [k] of them, at [k; 1]. *)
      int32 : bool; (* Captured as int32. *)
      cast : bool; (* The second result cast to [dt]. *)
    }
      -> sliced_case

let combine_name : Nx.combine -> string = function
  | Set -> "set"
  | Add -> "add"
  | Max -> "max"
  | Min -> "min"

let pp_sliced ppf (Sliced c) =
  let range ppf (a, b) = Format.fprintf ppf "%d..%d" a b in
  Format.fprintf ppf
    "%s %a width %d, pos%s [%s] at %a, other %a%s, updates [%s]"
    (combine_name c.combine) Nx.pp_dtype c.dt c.width
    (if c.int32 then " int32" else "")
    (String.concat ";" (Array.to_list (Array.map Int64.to_string c.pos)))
    range c.scattered range c.other
    (if c.cast then " cast" else "")
    (String.concat ";" (Array.to_list (Array.map string_of_float c.updates)))

(* The issue's program: an add of ones into [6; 4] at [pos.(1..7)], with
   [pos.(1..7)] cast to the dtype as the second result. *)
let sliced_examples =
  let issue = [| 0L; 1L; 2L; 3L; 0L; 1L; 2L |] in
  [
    Sliced
      {
        dt = f32;
        combine = Add;
        pos = issue;
        width = 4;
        scattered = (1, 7);
        other = (1, 7);
        updates = Array.make 6 1.;
        int32 = true;
        cast = true;
      };
    Sliced
      {
        dt = f64;
        combine = Set;
        pos = [| 3L; -1L; 0L; 2L; 2L |];
        width = 2;
        scattered = (0, 4);
        other = (2, 5);
        updates = [| 0.5; -0.; -2.; 4. |];
        int32 = false;
        cast = false;
      };
  ]

let sliced_cases =
  let open Gen in
  let range n =
    let* a = int_range 0 n in
    let+ b = int_range a n in
    (a, b)
  in
  let half = map (fun i -> Float.of_int i /. 2.) (int_range (-8) 8) in
  let update = frequency [ (1, constant (-0.)); (6, half) ] in
  (let* n = int_range 1 8 and+ width = int_range 1 4 in
   let* pos = array ~size:(constant n) (map Int64.of_int (int_range (-1) width))
   and+ scattered = range n
   and+ other = range n in
   let k = snd scattered - fst scattered in
   let* updates = array ~size:(constant k) update in
   let+ (Nx.Dtype.Any dt) = of_list [ Nx.Dtype.Any f32; Any f64 ]
   and+ combine = of_list [ Nx.Set; Add; Max; Min ]
   and+ int32 = bool
   and+ cast = bool in
   match Nx.Dtype.kind dt with
   | Float ->
       Sliced
         { dt; combine; pos; width; scattered; other; updates; int32; cast }
   | _ -> assert false)
  |> with_pp pp_sliced

let law_sliced (Sliced c) =
  Compiled.here ();
  let n = Array.length c.pos and k = snd c.scattered - fst c.scattered in
  let overlap =
    max (fst c.scattered) (fst c.other) < min (snd c.scattered) (snd c.other)
  in
  cover "the same slice twice" (c.scattered = c.other && k > 0);
  cover "overlapping slices" overlap;
  cover "an int32 capture" c.int32;
  cover "a position outside the axis"
    (Array.exists (fun p -> p < 0L || p >= Int64.of_int c.width) c.pos);
  let cap64 = Nx.create Nx.int64 [| n |] c.pos in
  let cap32 = Nx.create Nx.int32 [| n |] (Array.map Int64.to_int32 c.pos) in
  let slice (a, b) x = Nx.slice [ R (a, b) ] x in
  let positions () =
    if c.int32 then Nx.cast Nx.int64 (slice c.scattered cap32)
    else slice c.scattered cap64
  in
  let u = Nx.create c.dt [| k; 1 |] c.updates in
  let scatter () =
    let p = Nx.unsqueeze ~axes:[ 1 ] (positions ()) in
    Nx.scatter ~combine:c.combine ~axis:1 p u (Nx.zeros c.dt [| k; c.width |])
  in
  let check (type v s) (other : unit -> (v, s, Nx.host) Nx.t) =
    let f () = (scatter (), other ()) in
    let s, o = f () in
    let calls = Rune.evaluations () in
    let s', o' = Rune.jit T.(unit @-> returns (pair tensor tensor)) f () in
    Compiled.here ();
    equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
    equal ~msg:"the scatter" bits_t (bits s) (bits s');
    equal ~msg:"the other slice" codes_t (codes o) (codes o')
  in
  match (c.int32, c.cast) with
  | false, false -> check (fun () -> slice c.other cap64)
  | true, false -> check (fun () -> slice c.other cap32)
  | false, true -> check (fun () -> Nx.cast c.dt (slice c.other cap64))
  | true, true -> check (fun () -> Nx.cast c.dt (slice c.other cap32))

(* A gather's gradient scatters at its positions: positions sliced from a
   capture that the step's second result reads again give eager's gradient. *)
let test_sliced_grad () =
  Compiled.here ();
  let sin i = Float.sin (Float.of_int ((i * 7) + 1)) /. 3. in
  let logits = Nx.create f32 [| 6; 4 |] (Array.init 24 sin) in
  let tokens = Nx.create Nx.int32 [| 7 |] [| 0l; 1l; 2l; 3l; 0l; 1l; 2l |] in
  let loss l =
    let p = Nx.cast Nx.int64 (Nx.slice [ R (1, 7) ] tokens) in
    let picked =
      Nx.take_along_axis ~axis:1
        (Nx.unsqueeze ~axes:[ 1 ] p)
        (Nx.log_softmax ~axes:[ 1 ] l)
    in
    Nx.neg (Nx.sum picked)
  in
  let step l = (Rune.grad' loss l, loss l) in
  let g = Rune.jit T.(tensor @-> returns (pair tensor tensor)) step in
  let expected = Rune.grad' loss logits in
  let calls = Rune.evaluations () in
  let got, _ = g logits in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
  equal
    (array (float_rel ~rel:1e-5 ~abs:1e-6))
    (Nx.to_array (Nx.flatten expected))
    (Nx.to_array (Nx.flatten got))

(* Arguments rebuild their structure; a result of several arrays. *)
let test_structures () =
  Compiled.here ();
  let s =
    Nx.Ptree.(
      pair tensor (list tensor) @-> tensor @-> returns (pair tensor tensor))
  in
  let f (a, bs) c = (Nx.add a c, List.fold_left Nx.mul c bs) in
  let a = v [| 1.; 2. |] and bs = [ v [| 3.; 4. |]; v [| -0.; 5. |] ] in
  let c = v [| 0.5; -1. |] in
  let p, q = Rune.jit s f (a, bs) c and p', q' = f (a, bs) c in
  equal bits_t (bits p') (bits p);
  equal bits_t (bits q') (bits q)

(* A result lies where eager computation puts it: on the host, on either device
   of a set, or cut across the set. *)
let test_placements () =
  Compiled.here ();
  let x = v [| 1.; 2.; -0.; 4. |] in
  let f x y = Nx.add x (Nx.neg y) in
  let at (type d) (w : d where) =
    let msg = Format.asprintf "%a" pp_where w in
    let x = Nx.place (on w) x in
    let eager = f x x in
    let y = Rune.jit (pair_fn ()) f x x in
    equal ~msg:(msg ^ ": placement") (placement_t ()) (Nx.placement eager)
      (Nx.placement y);
    equal ~msg bits_t (bits eager) (bits y)
  in
  at Host;
  at (Device 0);
  at (Device 1);
  at Cut

(* A structure of fixed arrays only. *)
type 'd scaled = { values : 'd Nx.float32_t; factors : 'd Nx.float32_t }

let walk_scaled c s =
  let open T.Walk in
  let values = field c "values" tensor s.values in
  let factors = field c "factors" tensor s.factors in
  { values; factors }

(* A function that moves a structure from its walk compiles to eager's
   placement and bits, between devices of a set and from whole to cut. *)
let test_placed_structure () =
  Compiled.here ();
  let s =
    { values = v [| 1.; 2.; -0.; 4. |]; factors = v [| 0.5; -1.; 3.; nan |] }
  in
  let moved (type d) (src : d where) (dst : d where) =
    let msg = Format.asprintf "%a to %a" pp_where src pp_where dst in
    let f s =
      let s = T.place_fixed walk_scaled (on dst) s in
      Nx.mul s.values s.factors
    in
    let s = T.place_fixed walk_scaled (on src) s in
    let eager = f s in
    let y = Rune.jit T.(v walk_scaled @-> returns tensor) f s in
    equal ~msg:(msg ^ ": placement") (placement_t ()) (Nx.placement eager)
      (Nx.placement y);
    equal ~msg bits_t (bits eager) (bits y)
  in
  moved (Device 0) (Device 1);
  moved (Device 1) Cut;
  moved Cut (Device 0)

(* A function searched at a width gives eager's bits, as do the programs derived
   from it, over operands drawn to break it: -0., infinities, NaN. The operands
   share a shape, so each kernel is searched once. *)
let searched_f =
  Rune.jit ~beam:1 ~parallel:2 (pair_fn ()) (fun x y -> Nx.sub (Nx.mul x x) y)

let searched_cases =
  let open Gen in
  let pool = Array.map (Operand.value f32) Operand.pool in
  let element =
    frequency
      [
        (3, map (fun i -> pool.(i)) (int_range 0 (Array.length pool - 1)));
        (2, float_range (-4.) 4.);
      ]
  in
  let four = array ~size:(constant 4) element in
  pair four four

let law_searched (xs, ys) =
  Compiled.here ();
  let has p = Array.exists p xs || Array.exists p ys in
  cover "a -0." (has (fun e -> e = 0. && 1. /. e < 0.));
  cover "an infinity" (has (fun e -> Float.abs e = Float.infinity));
  cover "a NaN" (has Float.is_nan);
  let x = v xs and y = v ys in
  let f x y = Nx.sub (Nx.mul x x) y in
  equal bits_t (bits (f x y)) (bits (searched_f x y));
  equal ~msg:"its gradient" bits_t
    (bits (Rune.grad' (fun x -> Nx.sum (f x y)) x))
    (bits (Rune.grad' (fun x -> Nx.sum (searched_f x y)) x))

(* A constant on another device that the function places where it computes is
   copied there: the call compiles and gives eager's bits, at every dtype and
   for every view of the constant, each also one element into its storage. *)
module Away = (val Nx.devices [ Nx_support.memory 2 ])

type placed_case =
  | Placed_case :
      ('v, 's) Nx.dtype * int array * Operand.t * bool
      -> placed_case

let placed_cases =
  let open Gen in
  (let* s = shape in
   let* o = draw s in
   let+ (Nx.Dtype.Any dt) = of_list Nx.Dtype.all and+ skip = bool in
   Placed_case (dt, s, o, skip))
  |> with_pp (fun ppf (Placed_case (dt, s, o, skip)) ->
      Format.fprintf ppf "%a %a, %a%s" Nx.pp_dtype dt pp_shape s pp_view o.view
        (if skip then ", one element in" else ""))

(* [o]'s value of [dt] and [s], as {!Operand.make} makes it, over storage on
   [Away] whose first element it skips where [skip]. *)
let away (type v s) (dt : (v, s) Nx.dtype) s (o : Operand.t) ~skip :
    (v, s, Away.d) Nx.t =
  let b = base o.view s in
  let prefix = if skip then Offset 1 else Plain in
  let vs =
    if skip then Array.append [| Operand.F 1. |] o.values else o.values
  in
  let x = Nx.create dt (base prefix b) (Array.map (value dt) vs) in
  viewed o.view s (viewed prefix b (Nx.place Away.on x))

let placed (Placed_case (dt, s, o, skip)) =
  cover "a sub-byte dtype" (Nx.Dtype.bits dt < 8);
  cover "a view" (o.view <> Plain);
  cover "a permuted constant" (o.view = Permuted);
  cover "an offset constant" ((offset o || skip) && numel s > 1);
  cover "an offset view out of C order"
    (skip
    && numel s > 1
    && match o.view with Flipped | Strided | Permuted -> true | _ -> false);
  cover "a zero-size shape" (numel s = 0);
  let c = away dt s o ~skip in
  let f x = (Nx.neg x, Nx.place Nx.Host.on c) in
  let x = Nx.ones f32 [| 2 |] in
  let eager = codes (snd (f x)) in
  Batch.check
    (Batch.call T.tensor x T.(pair tensor tensor) f (fun (_, y) -> codes y))
    (fun y -> equal codes_t eager (y ()))

(* A case draws eight constants, whose calls compile to one program. *)
let law_placed cs =
  Compiled.here ();
  Batch.checks (List.map placed cs)

(* A step on a software device over a donated pool, a weight placed there, host
   values placed for each call, which share their memory, and a host constant
   the step places itself: once a first call has compiled it and uploaded the
   constant, a call copies nothing onto the device, and the pool is written in
   its own memory. The first pool is placed host memory, shared, so it lends
   nothing. *)
let test_placed_calls () =
  Compiled.here ();
  let device = Nx_support.memory 2 in
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let copied f =
    let y, events = Rig.Profile.take f in
    let count n = function
      | Rig.Profile.Copy { dst; bytes; _ } when Rig.equal dst device ->
          n + bytes
      | _ -> n
    in
    (y, List.fold_left count 0 events)
  in
  let table = Nx.create Nx.int64 [| 4 |] [| 3L; 0L; 2L; 1L |] in
  let step pool w at token =
    let slot = Nx.take ~axis:0 at (Nx.place Away.on table) in
    let row = Nx.mul w (Nx.cast f32 token) in
    let pool = Nx.scatter ~axis:0 (Nx.reshape [| 1; 1 |] slot) row pool in
    (pool, Nx.sum pool)
  in
  let g =
    Rune.jit
      T.(
        tensor @-> tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
      step
  in
  let w = Nx.place Away.on (Nx.reshape [| 1; 2 |] (v [| 0.5; -2. |])) in
  let pool = ref (Nx.place Away.on (Nx.zeros f32 [| 4; 2 |])) in
  let eager = ref (Nx.place Away.on (Nx.zeros f32 [| 4; 2 |])) in
  for i = 0 to 3 do
    let msg = Printf.sprintf "call %d" i in
    let host_at = Nx.create Nx.int64 [| 1 |] [| Int64.of_int i |] in
    let host_token = Nx.create Nx.int64 [| 1; 1 |] [| Int64.of_int (i + 1) |] in
    let before = address !pool in
    let calls = Rune.evaluations () in
    let (pool', sum), bytes =
      copied (fun () ->
          g (Nx.donate !pool) w (Nx.place Away.on host_at)
            (Nx.place Away.on host_token))
    in
    Compiled.here ();
    equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - calls);
    if i > 0 then begin
      equal ~msg:(msg ^ ": bytes copied onto the device") int 0 bytes;
      equal ~msg:(msg ^ ": the pool in place") memory_t before (address pool')
    end;
    let e, e_sum =
      step !eager w (Nx.place Away.on host_at) (Nx.place Away.on host_token)
    in
    equal ~msg bits_t (bits e) (bits pool');
    equal ~msg bits_t (bits e_sum) (bits sum);
    pool := pool';
    eager := e
  done

(* A set of the host and a software device: a program over it computes on the
   host. *)
let pair_set = lazy (Nx_support.devices [ Rig.host; Nx_support.memory 3 ])

let test_constant_result () =
  Compiled.here ();
  let module Pair = (val Lazy.force pair_set : Nx.Devices) in
  let on r x = Nx.place (Nx.Placement.device Pair.v r) x in
  let c = on (Nx_support.memory 3) (v [| 0.5; -2. |]) in
  let x = on Rig.host (v [| 1.; 2. |]) in
  let calls = Rune.evaluations () in
  let y, d =
    Rune.jit
      T.(tensor @-> returns (pair tensor tensor))
      (fun x -> (Nx.neg x, c))
      x
  in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
  equal bits_t (bits (v [| -1.; -2. |])) (bits y);
  equal ~msg:"on its device" (placement_t ()) (Nx.placement d) (Nx.placement c);
  equal bits_t (bits (v [| 0.5; -2. |])) (bits d)

(* A set no kernel library computes on, as a GPU set is outside a compiler:
   a software device and a device that does not run on the host. *)
let bare_set =
  lazy
    (let off = Nx_array_support.off_host () in
     (off, Nx.devices [ Nx_support.memory 3; off ]))

(* A constant result on the sibling of the device a program computes on, in a
   set without kernels: the call compiles, the result is the constant's values
   in fresh memory where the constant lies, and the computed result lies on its
   device. *)
let test_sibling_constant () =
  Compiled.here ();
  let off, bare = Lazy.force bare_set in
  let module Bare = (val bare : Nx.Devices) in
  let on r x = Nx.place (Nx.Placement.device Bare.v r) x in
  let c = on off (v [| 0.5; -2. |]) in
  let x = on (Nx_support.memory 3) (v [| 1.; 2. |]) in
  let memory y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y)) in
  let apart msg a b = not_equal ~msg memory_t (memory a) (memory b) in
  let f =
    Rune.jit
      T.(tensor @-> returns (pair tensor (pair tensor tensor)))
      (fun x -> (Nx.neg x, (c, c)))
  in
  let calls = Rune.evaluations () in
  let y, (d, d') = f x in
  let _, (e, _) = f x in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
  equal ~msg:"on its device" (placement_t ()) (Nx.placement d) (Nx.placement c);
  equal ~msg:"computed on the first" (placement_t ()) (Nx.placement y)
    (Nx.placement x);
  equal bits_t (bits (v [| -1.; -2. |])) (bits (Nx.place Nx.Host.on y));
  equal bits_t (bits (v [| 0.5; -2. |])) (bits (Nx.place Nx.Host.on d));
  apart "fresh" d c;
  apart "one memory per result" d d';
  apart "one memory per call" d e;
  (* A constant that is a view at an offset from a byte boundary, of whole and
     of sub-byte elements, is its own elements, and so is an empty one. *)
  let offset (type v s) msg (dt : (v, s) Nx.dtype) (e : v array) k =
    let made = Nx.create dt [| Array.length e |] e in
    let tail y = Nx.slice [ Rs (k, Array.length e, 1) ] y in
    let c = tail (on off made) and want = tail made in
    let calls = Rune.evaluations () in
    let _, d =
      Rune.jit
        T.(tensor @-> returns (pair tensor tensor))
        (fun x -> (Nx.neg x, c))
        x
    in
    Compiled.here ();
    equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - calls);
    equal ~msg:(msg ^ ": on its device") (placement_t ()) (Nx.placement d)
      (Nx.placement c);
    equal ~msg codes_t (raw want) (raw (Nx.place Nx.Host.on d))
  in
  offset "float32 at 1" f32 [| 1.; 2.; 3.; 4. |] 1;
  offset "uint4 at 2" Nx.uint4 [| 1; 2; 3; 4; 5 |] 2;
  offset "bit at 8" Nx.bit (Array.init 12 (fun k -> k mod 3 = 0)) 8;
  offset "empty" f32 [| 1.; 2. |] 2

(* A jit inside a jit is staged into the outer program, a call over constants
   included. *)
let test_nested () =
  Compiled.here ();
  let inner = Rune.jit' (fun x -> Nx.mul x x) in
  let c = v [| 3.; -0. |] in
  let outer = Rune.jit' (fun x -> Nx.add (inner x) (inner c)) in
  let x = v [| 1.; 2. |] in
  equal bits_t (bits (Nx.add (Nx.mul x x) (Nx.mul c c))) (bits (outer x))

(* An integer running sum wraps at its type: over the greatest value [m] twice,
   it is [m] then [m + m] wrapped, whose maximum is [m]. *)
let test_wrapped_max () =
  Compiled.here ();
  let case (Nx.Dtype.Any dt) =
    match Nx.Dtype.kind dt with
    | Signed | Unsigned ->
        let m = Nx.Dtype.max_value dt in
        let x = Nx.broadcast_to [| 2 |] (Nx.create dt [| 1 |] [| m |]) in
        let f x = Nx.max ~axes:[ 0 ] (Nx.cumsum ~axis:0 x) in
        let msg = Format.asprintf "%a" Nx.pp_dtype dt in
        [
          ((msg, codes (Nx.scalar dt m)), Batch.call T.tensor x T.tensor f codes);
        ]
    | Float | Complex | Boolean -> []
  in
  let expected, calls = List.split (List.concat_map case Nx.Dtype.all) in
  List.iter2
    (fun (msg, want) y -> equal ~msg codes_t want y)
    expected (Batch.run calls)

(* An odd count of values of 4 bits is padded to whole bytes, and a value's
   shift reads its place: the padding gates each value, and each selection of a
   maximum, of its decode and of its encode. *)
let test_padded_maxima () =
  Compiled.here ();
  let f (x, y) =
    let flipped = Nx.maximum (Nx.flip ~axes:[ 0 ] x) (Nx.abs x) in
    Nx.maximum (Nx.max ~axes:[ 1 ] ~keepdims:true x) (Nx.maximum y flipped)
  in
  let x =
    Nx.create Nx.float4_e2m1fn [| 3; 3 |]
      [| 1.; -6.; 0.5; -0.; 3.; -2.; 4.; 0.; -1.5 |]
  in
  let y = Nx.transpose x in
  let compiled = Batch.call T.(pair tensor tensor) (x, y) T.tensor f codes in
  equal codes_t (codes (f (x, y))) (List.hd (Batch.run [ compiled ]))

(* An evaluated program holds a value from the operation that makes it until
   the last that reads it, as eager code does: a chain of eight functions of a
   value cut across two devices, evaluated for a check of the value's sum,
   holds two of its values at once, where holding each until the call returns
   would hold eight, and so does one that also makes a value nothing reads at
   each step. A device's budget refuses an allocation only once what nothing
   reaches is collected. *)
let test_evaluated_memory () =
  let rigs =
    List.init 2 (fun k ->
        Result.get_ok
          (Rig.software (Printf.sprintf "rune-evaluated-%d" k)))
  in
  let module S = (val Nx_support.devices rigs) in
  let n = 65536 in
  let value = n / 2 * 4 in
  let x = Nx.place (S.split ~axis:0) (Nx.zeros f32 [| n |]) in
  (* [f x] within three values a device more than the devices hold. *)
  let fits f =
    let before = Rune.evaluations () in
    ignore (Sys.opaque_identity (f x));
    greater ~msg:"evaluated" int ~than:before (Rune.evaluations ());
    Memory.with_budget rigs
      ~extra:(Fun.const (3 * value))
      (fun () ->
        match f x with
        | y ->
            ignore (Sys.opaque_identity y);
            None
        | exception Rig.Out_of_memory (r, bytes) -> Some (Rig.name r, bytes))
  in
  let refused = option (pair string int) in
  let checked f x =
    declining (fun s -> Nx.less_s s 1.) (Nx.sum x);
    f x
  in
  let rec chain k x = if k = 0 then x else chain (k - 1) (Nx.sin x) in
  equal ~msg:"a chain" refused None (fits (Rune.jit' (checked (chain 8))));
  (* Each step also makes a value nothing reads. *)
  let rec unread k x =
    if k = 0 then x
    else begin
      ignore (Nx.cos x);
      unread (k - 1) (Nx.sin x)
    end
  in
  equal ~msg:"values nothing reads" refused None
    (fits (Rune.jit' (checked (unread 8))))

(* A call over values cut across two devices writes its donated state in
   place, and gives the bits it gives without donation. Compiled, each
   donated argument's piece lends its device's memory to the result's piece
   there. Evaluated, here for a check of the gradient, each donated argument,
   and each value an operation of the update makes, goes to the operation
   that reads it last, which writes its result there. Either way the update
   holds at most one temporary of a share beside the state. A compiled step
   given the results of the step before writes over them too. *)
let test_in_place ~checked () =
  if not checked then Compiled.here ();
  let rigs =
    List.init 2 (fun k ->
        Result.get_ok
          (Rig.software (Printf.sprintf "rune-in-place-%d" k)))
  in
  let module S = (val Nx_support.devices rigs) in
  let n = 65536 in
  let share = n / 2 * 4 in
  let fill k =
    Nx.init f32 [| n |] (fun i -> sin (Float.of_int ((k * n) + i.(0))))
  in
  let cut k =
    let x = Nx.place (S.split ~axis:0) (fill k) in
    Nx.add x (Nx.zeros_like x)
  in
  let state = T.(pair tensor tensor) in
  let update =
    Rune.jit
      T.(state @-> tensor @-> returns state)
      (fun (w, m) g ->
        if checked then declining Nx.isfinite (Nx.sum g);
        let m = Nx.add (Nx.mul_s m 0.9) (Nx.mul_s g 0.1) in
        let s = Nx.add_s (Nx.sqrt (Nx.abs g)) 1e-3 in
        (Nx.sub w (Nx.mul_s (Nx.div m s) 1e-3), m))
  in
  let g = cut 2 in
  let w0, m0 = update (cut 0, cut 1) g in
  let w0', m0' = if checked then (w0, m0) else update (w0, m0) g in
  let before = Rune.evaluations () in
  let w, m = (cut 0, cut 1) in
  (* Two steps, the second given the first's results donated. *)
  let step w m =
    Memory.with_budget rigs ~extra:(Fun.const share) (fun () ->
        update (Nx.donate w, Nx.donate m) g)
  in
  let w1, m1 = step w m in
  equal ~msg:"the weights" bits_t (bits w0) (bits w1);
  equal ~msg:"the moment" bits_t (bits m0) (bits m1);
  (* An evaluated call's result shares its argument's memory for good. *)
  if not checked then begin
    let w2, m2 = step w1 m1 in
    equal ~msg:"the weights after two steps" bits_t (bits w0') (bits w2);
    equal ~msg:"the moment after two steps" bits_t (bits m0') (bits m2)
  end;
  if checked then
    greater ~msg:"evaluated" int ~than:before (Rune.evaluations ())
  else equal ~msg:"compiled" int before (Rune.evaluations ())

(* Programs over values cut across two devices, compiled, each donated
   argument's pieces lending their devices' memory: arguments drawn from
   fewer sources, so that one value may be donated twice, and outputs that
   may repeat one value. Donated or not, a call gives the same bits, and its
   results lie apart from one another and from the arguments it did not
   consume. *)
type expr =
  | Arg of int
  | Neg of expr
  | Scale of expr
  | Add of expr * expr
  | Mul of expr * expr

type donating = {
  sources : int list;
  donated : bool list;
  outs : expr list;
  repeats : int list;
}

let cut2_set =
  lazy
    (Nx_support.devices
       (List.init 2 (fun k ->
            Result.get_ok (Rig.software (Printf.sprintf "rune-donating-%d" k)))))

let donating_case =
  let open Gen in
  bind (int_range 1 3) (fun n ->
      let rec two d = pair (expr d) (expr d)
      and expr d =
        if d = 0 then map (fun k -> Arg k) (int_range 0 (n - 1))
        else
          frequency
            [
              (2, map (fun k -> Arg k) (int_range 0 (n - 1)));
              (1, map (fun e -> Neg e) (expr (d - 1)));
              (1, map (fun e -> Scale e) (expr (d - 1)));
              (2, map (fun (a, b) -> Add (a, b)) (two (d - 1)));
              (2, map (fun (a, b) -> Mul (a, b)) (two (d - 1)));
            ]
      in
      bind (list ~size:(constant n) (int_range 0 (n - 1))) (fun sources ->
          bind (list ~size:(constant n) bool) (fun donated ->
              bind (list ~size:(int_range 1 3) (expr 3)) (fun outs ->
                  map
                    (fun repeats -> { sources; donated; outs; repeats })
                    (list ~size:(int_range 0 2)
                       (int_range 0 (List.length outs - 1)))))))

(* One value donated twice, [neg a + b]; and one result returned twice. *)
let donating_examples =
  [
    {
      sources = [ 0; 0 ];
      donated = [ true; true ];
      outs = [ Add (Neg (Arg 0), Arg 1) ];
      repeats = [];
    };
    {
      sources = [ 0 ];
      donated = [ true ];
      outs = [ Neg (Arg 0) ];
      repeats = [ 0 ];
    };
  ]

let law_donating c =
  Compiled.here ();
  let module Cut2 = (val Lazy.force cut2_set : Nx.Devices) in
  let value i =
    let x =
      Nx.place (Cut2.split ~axis:0)
        (Nx.init f32 [| 8 |] (fun j ->
             Float.of_int (((i + 1) * 7) + j.(0)) /. 4.))
    in
    Nx.add x (Nx.zeros_like x)
  in
  let rec eval args = function
    | Arg k -> List.nth args k
    | Neg e -> Nx.neg (eval args e)
    | Scale e -> Nx.mul_s (eval args e) 0.5
    | Add (a, b) -> Nx.add (eval args a) (eval args b)
    | Mul (a, b) -> Nx.mul (eval args a) (eval args b)
  in
  let f args =
    let ys = List.map (eval args) c.outs in
    ys @ List.map (List.nth ys) c.repeats
  in
  let g = Rune.jit T.(list tensor @-> returns (list tensor)) f in
  let n = List.length c.sources in
  let reference =
    let vs = List.init n value in
    List.map bits (g (List.map (List.nth vs) c.sources))
  in
  let vs = List.init n value in
  let args = List.map (List.nth vs) c.sources in
  (* A source donated at any position is one handle at each of its
     positions. *)
  let held =
    List.mapi
      (fun k x ->
        if List.exists2 (fun s d -> d && s = k) c.sources c.donated then
          Nx.donate x
        else x)
      vs
  in
  let given = List.map (List.nth held) c.sources in
  let donates = List.exists Fun.id c.donated in
  (* Whether a donated argument's source is another argument's too. *)
  let repeated =
    List.exists Fun.id
      (List.mapi
         (fun i d ->
           d
           && List.exists Fun.id
                (List.mapi
                   (fun j s -> j <> i && s = List.nth c.sources i)
                   c.sources))
         c.donated)
  in
  cover "a donated argument" donates;
  cover "a handle given twice" repeated;
  cover "a repeated output" (c.repeats <> []);
  let before = Rune.evaluations () in
  let ys = g given in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before);
  equal ~msg:"donated or not, the bits" (list bits_t) reference
    (List.map bits ys);
  (* Each result's buffers, then those of each argument still alive. *)
  let buffers x =
    Iarray.to_list (Iarray.map Nx_array.buffer (Nx.Repr.shards ~by:"test" x))
  in
  let named what i x =
    List.map (fun b -> (Printf.sprintf "%s %d" what i, b)) (buffers x)
  in
  let results = List.concat (List.mapi (named "result") ys) in
  let alive =
    List.concat
      (List.mapi
         (fun i x ->
           (* An argument lives where no position donates its source. *)
           let src = List.nth c.sources i in
           let given j d = d && List.nth c.sources j = src in
           if List.exists Fun.id (List.mapi given c.donated) then []
           else named "argument" i x)
         args)
  in
  let rec apart = function
    | [] -> ()
    | (a, b) :: rest ->
        List.iter
          (fun (a', b') ->
            if a <> a' && Rig.Buffer.overlaps b b' then
              fail (Printf.sprintf "%s shares memory with %s" a a'))
          (rest @ alive);
        apart rest
  in
  apart results

(* Fresh results: compiled and evaluated, a result has memory of its own, apart
   from the arguments', the captures' and the other results'. *)
let test_fresh () =
  Compiled.here ();
  let x = v [| 1.; 2. |] in
  let b = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let memory y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y)) in
  let compiled = Rune.jit' (fun x -> x) x in
  not_equal ~msg:"compiled" memory_t b (memory compiled);
  equal bits_t (bits x) (bits compiled);
  (* An argument result of a program over values cut across two devices, and
     of an evaluated one, a check over them, is a copy too, which keeps its
     values once the argument's memory is consumed. *)
  let xs = Nx.place (on Cut) (v [| 1.; -0.; 3.; 4. |]) in
  let before = Rune.evaluations () in
  let r = Rune.jit' (fun x -> x) xs in
  Compiled.here ();
  equal ~msg:"compiled over two devices" int 0 (Rune.evaluations () - before);
  ignore (Nx.to_array (Nx.neg (Nx.donate xs)));
  equal ~msg:"a cut argument result is a copy" bits_t
    (bits (v [| 1.; -0.; 3.; 4. |]))
    (bits r);
  let xd = Nx.place (on Cut) (v [| 1.; -0.; 3.; 4. |]) in
  let checked x =
    declining (fun r -> Nx.less_s r 10.) x;
    x
  in
  let before = Rune.evaluations () in
  let r = Rune.jit' checked xd in
  greater ~msg:"evaluated" int ~than:before (Rune.evaluations ());
  ignore (Nx.to_array (Nx.neg (Nx.donate xd)));
  equal ~msg:"an evaluated argument result is a copy" bits_t
    (bits (v [| 1.; -0.; 3.; 4. |]))
    (bits r);
  let c = v [| 5.; -0. |] in
  let rooted =
    Rune.jit
      T.(tensor @-> returns (pair tensor tensor))
      (fun x ->
        let r =
          Rune.root T.tensor ~residual:(fun y -> Nx.sub y x) (fun () -> x)
        in
        (r, c))
  in
  let r, k = rooted x in
  let held = Nx.Repr.read ~by:"test" c Nx_array.buffer in
  not_equal ~msg:"evaluated, a captured result" memory_t held (memory k);
  equal bits_t (bits x) (bits r);
  equal bits_t (bits c) (bits k);
  (* A result that is a view of an argument or a capture. *)
  let viewed =
    Rune.jit
      T.(tensor @-> returns (pair tensor (pair tensor tensor)))
      (fun x ->
        let r =
          Rune.root T.tensor ~residual:(fun y -> Nx.sub y x) (fun () -> x)
        in
        (r, (Nx.reshape [| 2; 1 |] x, Nx.reshape [| 1; 2 |] c)))
  in
  let _, (vx, vc) = viewed x in
  not_equal ~msg:"evaluated, a view of an argument" memory_t b (memory vx);
  not_equal ~msg:"evaluated, a view of a capture" memory_t held (memory vc);
  equal bits_t (bits x) (bits (Nx.reshape [| 2 |] vx));
  equal bits_t (bits c) (bits (Nx.reshape [| 2 |] vc));
  (* A capture a construct's function returns: a scan's carry, a branch. *)
  let carried =
    Rune.jit
      T.(tensor @-> returns (pair tensor (pair tensor tensor)))
      (fun x ->
        let r =
          Rune.root T.tensor ~residual:(fun y -> Nx.sub y x) (fun () -> x)
        in
        let s =
          fst (Rune.scan' (fun _ r -> (c, r)) ~init:x (Nx.reshape [| 2; 1 |] x))
        in
        let b =
          Rune.cond' (Nx.greater_s (Nx.sum x) 0.) (fun () -> c) (fun () -> x)
        in
        (r, (s, b)))
  in
  let _, (s, b) = carried x in
  not_equal ~msg:"evaluated, a scan's captured carry" memory_t held (memory s);
  not_equal ~msg:"evaluated, a captured branch" memory_t held (memory b);
  equal bits_t (bits c) (bits s);
  equal bits_t (bits c) (bits b);
  (* A result and a view of it. *)
  let twice =
    Rune.jit
      T.(tensor @-> returns (pair tensor tensor))
      (fun x ->
        let r =
          Rune.root T.tensor
            ~residual:(fun y -> Nx.sub y x)
            (fun () -> Nx.add_s x 1.)
        in
        (r, Nx.reshape [| 2; 1 |] r))
  in
  let r, w = twice x in
  let mem y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y)) in
  not_equal ~msg:"evaluated, a view of a result" memory_t (mem r) (mem w);
  equal bits_t (bits (Nx.add_s x 1.)) (bits r);
  equal bits_t (bits r) (bits (Nx.reshape [| 2 |] w))

(* [f ()], the host's kernels in tolk's own instructions if [on], by Clang if
   not. *)
let under on f = Tolk.Setting.(context [ B (machine_code, Some on) ] f)

(* The host's kernels in tolk's own instructions and through Clang are variants
   of one program: a call under the other setting runs neither the first's nor
   compiles it again. *)
let test_renderers () =
  List.iter (fun on -> under on Compiled.here) [ false; true ];
  let g = Rune.jit' (fun x -> Nx.add x x) in
  let x = Nx.create Nx.float32 [| 3 |] [| 1.; 2.; 3. |] in
  let call on =
    let before = Rune.variants () in
    let y, ks = Tolk.Compile.kernels (fun () -> under on (fun () -> g x)) in
    equal (array float_exact) [| 2.; 4.; 6. |] (Nx.to_array y);
    let written (k : Tolk.Compile.kernel) = Tolk.Renderer.selects k.renderer in
    (Rune.variants () - before, List.map written ks)
  in
  equal
    (list (pair int (list bool)))
    [ (1, [ false ]); (1, [ true ]); (0, []); (0, []) ]
    (List.map call [ false; true; false; true ])

(* One kernel reduces an axis by a sum, a maximum and a minimum, in each order.
   The sum adds in blocks of at most 256 terms. The last is short where no
   divisor of the length is from 128 to 256, and its loop's trips are read from
   the loop over the blocks. The elements are integers, whose sums are exact in
   any order. Each order runs in tolk's own instructions, then by Clang, which
   it needs. *)
let short_blocks = [ 257; 2049; 8191 ]

let orders =
  let sum = ("sum", fun x -> Nx.sum x) in
  let max = ("max", fun x -> Nx.max x) and min = ("min", fun x -> Nx.min x) in
  [
    [ sum; max ];
    [ max; sum ];
    [ sum; max; min ];
    [ sum; min; max ];
    [ max; sum; min ];
    [ min; sum; max ];
    [ max; min; sum ];
    [ min; max; sum ];
  ]

let law_short_blocks (on, reductions) =
  under on @@ fun () ->
  Compiled.here ();
  let weigh k y = Nx.mul_s y (Float.of_int (k + 1)) in
  let f x =
    List.mapi (fun k (_, reduce) -> weigh k (reduce x)) reductions
    |> List.fold_left Nx.add (Nx.zeros Nx.float32 [||])
  in
  let holds n =
    let x = Nx.init Nx.float32 [| n |] (fun i -> Float.of_int (i.(0) mod 7)) in
    let msg = Printf.sprintf "%d elements" n in
    equal ~msg float_exact (Nx.item [] (f x)) (Nx.item [] (Rune.jit' f x))
  in
  List.iter holds short_blocks

(* An argument whose memory starts off 16 bytes binds where it lies, through a
   program compiled for that phase. *)
let test_phase () =
  Compiled.here ();
  let f = Rune.jit' (fun x -> Nx.add x x) in
  let at first =
    let b = Rig.Buffer.create Rig.host 64 in
    let a =
      Nx_array.v Nx.float32
        (Nx_array.Layout.contiguous (Iarray.of_list [ 4 ]))
        (Rig.Buffer.view b ~first ~length:16)
    in
    Nx_array.(set a (Iarray.of_list [ 0 ]) 1.);
    Nx_array.(set a (Iarray.of_list [ 1 ]) (-0.));
    Nx_array.(set a (Iarray.of_list [ 2 ]) 2.5);
    Nx_array.(set a (Iarray.of_list [ 3 ]) Float.nan);
    Nx.Repr.of_array Nx.Host.v a
  in
  List.iter
    (fun first ->
      let x = at first in
      equal
        ~msg:(Printf.sprintf "at byte %d" first)
        bits_t
        (bits (Nx.add x x))
        (bits (f x)))
    [ 0; 4; 8; 12; 0 ]

(* A view of a host value binds where it lies, at any element: a scatter's
   updates, a sort's operand and attention's queries are read in place, the
   kernels a view at element [k] runs as many as at element [0], and the call
   gives eager's bits, attention's within [1e-5] of each of eager's values
   relative to it, as its contractions on the host round (test_attention.ml
   holds them to rune.mli's bound). *)
let test_views_in_place () =
  let x =
    Nx.create f32 [| 24 |] (Array.init 24 (fun i -> Float.of_int (i mod 7)))
  in
  let view k n = Nx.slice [ Nx.R (k, k + n) ] x in
  let p = Nx.create Nx.int64 [| 4 |] [| 7L; 0L; 3L; 5L |] in
  let scatter u = Nx.scatter ~axis:0 p u (Nx.zeros f32 [| 8 |]) in
  let sort u = fst (Nx.sort u) in
  let kv =
    Nx.Dense
      {
        k = Nx.create f32 [| 1; 1; 4; 4 |] (Array.init 16 Float.of_int);
        v = Nx.create f32 [| 1; 1; 4; 4 |] (Array.init 16 Float.of_int);
      }
  in
  let attention u =
    fst (Nx.attention ~acc:f32 ~kv (Nx.reshape [| 1; 1; 4; 4 |] u))
  in
  let check ?(near = false) name f n =
    let run k =
      let g = Rune.jit' f in
      let y = ref None in
      let (), ks = Tolk.Compile.kernels (fun () -> y := Some (g (view k n))) in
      let msg = Printf.sprintf "%s at element %d" name k in
      let e = f (view k n) and y = Option.get !y in
      if near then
        Array.iter2
          (fun a b ->
            at_most ~msg float_exact ~than:(1e-5 *. Float.abs a)
              (Float.abs (a -. b)))
          (Nx.to_array e) (Nx.to_array y)
      else equal ~msg bits_t (bits e) (bits y);
      List.length ks
    in
    let at_zero = run 0 in
    List.iter
      (fun k ->
        equal
          ~msg:(Printf.sprintf "%s kernels at element %d" name k)
          int at_zero (run k))
      [ 1; 2; 3; 4; 5 ]
  in
  Compiled.here ();
  check "scatter" scatter 4;
  check "sort" sort 4;
  check ~near:true "attention" attention 16

(* A first call's lowerings (rune.mli, [Rune.lowerings]): a fresh compiled
   function's first call lowers its program once where the program lies on one
   device and the argument's run starts at phase [0], whatever its layout and
   donation, and once more otherwise. A split program's first lowering is over
   C-contiguous pieces at phase [0] that none donates. *)

type first_layout = Plain_first | Transposed_first | Offset_first of int

type first_case = {
  wide : bool;
  rows : int;
  first_layout : first_layout;
  donates : bool;
  split : bool;
}

let pp_first_case ppf c =
  Format.fprintf ppf "%s [%d; 2] %s%s%s"
    (if c.wide then "float64" else "float32")
    c.rows
    (match c.first_layout with
    | Plain_first -> "contiguous"
    | Transposed_first -> "transposed"
    | Offset_first k -> Printf.sprintf "at element %d" k)
    (if c.donates then " donated" else "")
    (if c.split then " cut over two devices" else "")

let first_cases =
  let open Gen in
  (let* split = frequency [ (4, constant false); (1, constant true) ] in
   let* wide = bool and+ donates = bool in
   if split then
     (* Pieces of [2; 2], each run a multiple of 16 bytes. *)
     constant { wide; rows = 4; first_layout = Plain_first; donates; split }
   else
     let+ rows = frequency [ (1, constant 0); (4, int_range 1 4) ]
     (* Element 4 starts a run 16 or 32 bytes in, at phase [0] at either width,
        where [int_range 1 7] is at phase [0] in about 1 draw in 4. *)
     and+ first_layout =
       let k = frequency [ (2, int_range 1 7); (1, constant 4) ] in
       frequency
         [
           (1, constant Plain_first);
           (1, constant Transposed_first);
           (2, map (fun k -> Offset_first k) k);
         ]
     in
     { wide; rows; first_layout; donates; split })
  |> with_pp pp_first_case

(* The bytes by which the argument's run starts past 16. *)
let first_phase c =
  let bytes = if c.wide then 8 else 4 in
  match c.first_layout with
  | Offset_first k when c.rows > 0 -> k * bytes mod 16
  | Plain_first | Transposed_first | Offset_first _ -> 0

let first_arg (type s) (dt : (float, s) Nx.dtype) c =
  let n = c.rows * 2 in
  let values k = Array.init k (fun i -> Float.of_int (i - 3) *. 0.5) in
  match c.first_layout with
  | Plain_first -> Nx.create dt [| c.rows; 2 |] (values n)
  | Transposed_first -> Nx.transpose (Nx.create dt [| 2; c.rows |] (values n))
  | Offset_first k ->
      (* Memory that starts [k] elements into its buffer, as [test_phase]'s. *)
      let size = Nx.Dtype.bits dt / 8 in
      let x = Nx.create dt [| c.rows; 2 |] (values n) in
      let b = Rig.Buffer.create Rig.host ((k + n) * size) in
      let run = Rig.Buffer.view b ~first:(k * size) ~length:(n * size) in
      if n > 0 then
        Rig.Buffer.copy
          ~src:(Nx.Repr.read ~by:"test" x Nx_array.buffer)
          ~dst:run;
      Nx.Repr.of_array Nx.Host.v
        (Nx_array.v dt
           (Nx_array.Layout.contiguous (Iarray.of_list [ c.rows; 2 ]))
           run)

(* The lowerings and bits of a fresh compiled function's first call over [x],
   and eager's bits. *)
let first_lowerings ~donates x =
  let expected = bits (Nx.mul_s x 2.) in
  let f = Rune.jit' (fun x -> Nx.mul_s x 2.) in
  let before = Rune.lowerings () in
  let y = f (if donates then Nx.donate x else x) in
  let got = bits y in
  (Rune.lowerings () - before, expected, got)

let law_first_lowering c =
  Compiled.here ();
  cover "a C-contiguous argument"
    ((not c.split) && c.first_layout = Plain_first && c.rows > 0);
  cover "a transposed view" (c.first_layout = Transposed_first && c.rows > 1);
  cover "a donated argument" ((not c.split) && c.donates && c.rows > 0);
  cover "a zero-size argument" (c.rows = 0);
  cover "a run off 16 bytes" (first_phase c <> 0);
  cover "a run at a multiple of 16 bytes past its buffer's start"
    ((match c.first_layout with Offset_first _ -> true | _ -> false)
    && c.rows > 0
    && first_phase c = 0);
  cover "a split program" c.split;
  cover "a donated split program" (c.split && c.donates);
  let lowered, expected, got =
    let run (type s) (dt : (float, s) Nx.dtype) =
      let x = first_arg dt c in
      if c.split then first_lowerings ~donates:c.donates (Nx.place (on Cut) x)
      else first_lowerings ~donates:c.donates x
    in
    if c.wide then run f64 else run f32
  in
  let once = if c.split then not c.donates else first_phase c = 0 in
  equal bits_t expected got;
  Compiled.here ();
  equal ~msg:"lowerings" int (if once then 1 else 2) lowered

(* A software device that counts the eager kernels it runs. *)

module C = Nx_support.Counting

let count_set = lazy (Nx.devices ~kernels:(module C) [ Nx_support.memory 0 ])

(* A custom rule's primal, a linear call's function and a remat's function
   compile with the program that calls them: a compiled call over them runs no
   eager kernel, under reverse mode too. The functions are exact, so the
   compiled values are eager's bits. *)
let test_constructs () =
  Compiled.here ();
  let module Count = (val Lazy.force count_set : Nx.Devices) in
  let tensor = T.tensor in
  let square x = Nx.mul x x in
  let square_vjp =
    Rune.custom_vjp tensor tensor (fun x ->
        (square x, fun ct -> Nx.mul ct (Nx.mul_s x 2.)))
  in
  let square_jvp =
    Rune.custom_jvp tensor tensor (fun x ->
        (square x, fun dx -> Nx.mul dx (Nx.mul_s x 2.)))
  in
  let triple =
    Rune.custom_transpose tensor tensor
      (fun v -> Nx.mul_s v 3.)
      ~transpose:(fun w -> Nx.mul_s w 3.)
  in
  let twice =
    Rune.remat T.(tensor @-> returns tensor) (fun x -> square (square x))
  in
  let x = Nx.place Count.on (v [| 0.5; -1.; 2. |]) in
  let compiled name f =
    let g = Rune.jit' f in
    let expected = f x in
    ignore (g x);
    C.reset ();
    let y = g x in
    Compiled.here ();
    equal ~msg:(name ^ ": no eager kernel") int 0 (C.calls ());
    equal ~msg:name bits_t (bits expected) (bits y)
  in
  let grad f x = Rune.grad' (fun x -> Nx.sum (f x)) x in
  compiled "custom_vjp" (fun x -> Nx.add (square_vjp x) x);
  compiled "custom_jvp" (fun x -> Nx.add (square_jvp x) x);
  compiled "custom_transpose" triple;
  compiled "remat" twice;
  compiled "grad of a custom_vjp" (grad square_vjp);
  compiled "grad of a custom_jvp" (grad square_jvp);
  compiled "grad of a custom_transpose" (grad triple);
  compiled "grad of a remat" (grad twice)

(* Donation

   A donated value dies at its donation, and a compiled call consumes the
   handles among its arguments, naming itself in their refusals. A result takes
   a donated argument's memory where it reads the argument at its own index or
   nothing reads the argument, as many results as the fitting pairs allow, and
   its values are eager's either way. *)

let fresh xs = Nx.create f32 [| Array.length xs |] xs

(* [g (Nx.donate x)] and whether it wrote its result into [x]'s memory. *)
let in_place g x =
  Compiled.here ();
  let b = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let y = g (Nx.donate x) in
  let a = Option.get (Nx.Repr.array ~by:"test" y) in
  ((b, Nx_array.buffer a), y)

(* [takes ~msg l (b, a)] checks that buffer [a] lies in [b]'s memory iff [l]. *)
let takes ?msg l (b, a) =
  if l then equal ?msg memory_t b a else not_equal ?msg memory_t b a

(* [x] dead from its donation. *)
let dead x =
  let dims = Array.to_list (Array.map string_of_int (Nx.shape x)) in
  let sub =
    Printf.sprintf "float32 [%s] was donated" (String.concat "; " dims)
  in
  raises_match (fun e ->
      match e with
      | Invalid_argument m -> String.ends_with ~suffix:sub m
      | _ -> false)
    (fun () -> ignore (Nx.to_array x))

(* [h] a handle whose memory a call took or freed. *)
let spent h =
  Compiled.here ();
  invalid ~sub:"was donated to Rune.jit" (fun () -> Nx.to_array h)

let test_consumed () =
  Compiled.here ();
  let g = Rune.jit (pair_fn ()) Nx.add in
  let x = fresh [| 1.; 2. |] and y = fresh [| 3.; 4. |] in
  let h = Nx.donate x in
  equal bits_t (bits (fresh [| 4.; 6. |])) (bits (g h y));
  dead x;
  spent h;
  equal ~msg:"the other argument lives" bits_t
    (bits (fresh [| 3.; 4. |]))
    (bits y)

(* A value donated inside a transformation dies at the donation: a traced
   argument and a captured value, under [jit], [grad] and [vmap]. *)
let test_dies_inside () =
  Compiled.here ();
  let raised ~msg f =
    raises_match ~msg (Exn.invalid_arg ~sub:"Nx.add: float32 [2] was donated") f
  in
  let traced x = Nx.add x (Nx.exp (Nx.donate x)) in
  let captured c x =
    let y = Nx.mul x (Nx.exp (Nx.donate c)) in
    Nx.add c y
  in
  let x = fresh [| 1.; 2. |] in
  raised ~msg:"jit, traced" (fun () -> Rune.jit' traced x);
  raised ~msg:"grad, traced" (fun () ->
      Rune.grad' (fun x -> Nx.sum (traced x)) x);
  raised ~msg:"vmap, traced" (fun () ->
      Rune.vmap' traced (Nx.create f32 [| 3; 2 |] (Array.make 6 1.)));
  raised ~msg:"jit, captured" (fun () ->
      Rune.jit' (captured (fresh [| 1.; 2. |])) x);
  raised ~msg:"grad, captured" (fun () ->
      Rune.grad' (fun x -> Nx.sum (captured (fresh [| 1.; 2. |]) x)) x);
  raised ~msg:"vmap, captured" (fun () ->
      Rune.vmap'
        (captured (fresh [| 1.; 2. |]))
        (Nx.create f32 [| 3; 2 |] (Array.make 6 1.)));
  (* A read of a donated dual's element raises before its primal is read. *)
  invalid ~sub:"Nx.item: float32 [2] was donated" (fun () ->
      Rune.jvp'
        (fun x ->
          ignore (Nx.donate x);
          Nx.scalar f32 (Nx.item [ 0 ] x))
        x (fresh [| 1.; 1. |]));
  (* A result its function donated reads as it was traced, where the
     function applied eagerly returns a dead value. *)
  let returned x =
    ignore (Nx.donate x);
    x
  in
  dead (returned (fresh [| 1.; 2. |]));
  let rows = Nx.create f32 [| 3; 2 |] (Array.init 6 Float.of_int) in
  equal ~msg:"jit" bits_t (bits x) (bits (Rune.jit' returned x));
  equal ~msg:"vmap" bits_t (bits rows) (bits (Rune.vmap' returned rows));
  let y, t = Rune.jvp' returned x x in
  equal ~msg:"jvp" (Testable.pair bits_t bits_t) (bits x, bits x)
    (bits y, bits t);
  equal ~msg:"grad" bits_t
    (bits (Nx.scalar f32 1.))
    (bits (Rune.grad' returned (Nx.scalar f32 2.)));
  (* One the function captures raises, as a read of it does. A compiled call
     names its entry point. *)
  let captured () =
    let c = fresh [| 5.; 6. |] in
    fun _ ->
      ignore (Nx.donate c);
      c
  in
  dead (captured () x);
  invalid ~sub:"Rune.jit': float32 [2] was donated" (fun () ->
      Rune.jit' (captured ()) x);
  invalid ~sub:"Rune.jit: float32 [2] was donated" (fun () ->
      Rune.jit T.(tensor @-> returns tensor) (captured ()) x);
  invalid ~sub:"float32 [2] was donated" (fun () ->
      Rune.vmap' (captured ()) rows);
  (* A function that reads its argument, then donates it, computes as it
     does eagerly: its program reads the argument before the donation. *)
  let late x =
    let s = Nx.sin x in
    Nx.add s (Nx.exp (Nx.donate x))
  in
  let eager = late (fresh [| 1.; 2. |]) in
  let within = float_exact in
  equal ~msg:"jit" (array within) (Nx.to_array eager)
    (Nx.to_array (Rune.jit' late (fresh [| 1.; 2. |])));
  equal ~msg:"vmap" (array within)
    (Nx.to_array (Nx.stack [ eager; eager ]))
    (Nx.to_array
       (Rune.vmap' late (Nx.stack [ fresh [| 1.; 2. |]; fresh [| 1.; 2. |] ])));
  let a = fresh [| 1.; 2. |] in
  equal ~msg:"grad" (array within)
    (Nx.to_array (Nx.add (Nx.cos a) (Nx.exp a)))
    (Nx.to_array (Rune.grad' (fun x -> Nx.sum (late x)) (fresh [| 1.; 2. |])))

(* A construct traces its functions at the call, so a donation in one happens
   there: in a branch not taken, and once for a loop's step. *)
let test_dies_in_construct () =
  Compiled.here ();
  let yes = Nx.scalar Nx.bool true in
  let c = fresh [| 1.; 2. |] in
  equal ~msg:"a branch not taken" bits_t (bits (fresh [| 0.; 0. |]))
    (bits
       (Rune.cond' (Nx.scalar Nx.bool false)
          (fun () -> Nx.exp (Nx.donate c))
          (fun () -> Nx.zeros f32 [| 2 |])));
  dead c;
  let c = fresh [| 1.; 2. |] in
  invalid ~sub:"Nx.neg: float32 [2] was donated" (fun () ->
      Rune.cond' yes (fun () -> Nx.neg c) (fun () -> Nx.exp (Nx.donate c)));
  (* Three steps, its [until] never met: the step's donation happens once. *)
  let k = fresh [| 1.; 2. |] in
  let step c = Nx.add c (Nx.exp (Nx.donate k)) in
  let never c = Nx.less_s (Nx.sum c) (-1.) in
  invalid ~sub:"Rune.iterate': until is still false after max = 3 steps"
    (fun () -> Rune.iterate' ~max:3 ~until:never step (fresh [| 0.; 0. |]));
  dead k;
  let k = fresh [| 1.; 2. |] in
  invalid ~sub:"Nx.add: float32 [2] was donated" (fun () ->
      Rune.iterate' ~max:3 ~until:never
        (fun c -> Nx.add (Nx.exp (Nx.donate k)) (Nx.add c k))
        (fresh [| 0.; 0. |]));
  (* jit traces at the first call of each key: a later call reuses the
     program, and a new shape retraces it, donating again. *)
  let c = fresh [| 1.; 2. |] in
  let g = Rune.jit' (fun x -> Nx.add x (Nx.exp (Nx.donate c))) in
  let c' = fresh [| 1.; 2. |] in
  let expected =
    Rune.jit' (fun x -> Nx.add x (Nx.exp c')) (Nx.zeros f32 [| 2 |])
  in
  equal ~msg:"the first key" bits_t (bits expected)
    (bits (g (Nx.zeros f32 [| 2 |])));
  equal ~msg:"the first key again" bits_t (bits expected)
    (bits (g (Nx.zeros f32 [| 2 |])));
  invalid ~sub:"Nx.donate: float32 [2] was donated" (fun () ->
      g (Nx.zeros f32 [| 3; 2 |]))

(* A compiled function reads what it captures at the first call of each key
   and keeps it. A constant the function reads and then donates computes as
   it does eagerly, under each construct and transformation inside the
   function. *)
let test_read_then_donated () =
  Compiled.here ();
  let yes = Nx.scalar Nx.bool true in
  let check ~msg f =
    let late c x =
      let y = f c x in
      ignore (Nx.donate c);
      y
    in
    let eager = late (fresh [| 10.; 20. |]) (fresh [| 1.; 2. |]) in
    equal ~msg bits_t (bits eager)
      (bits (Rune.jit' (late (fresh [| 10.; 20. |])) (fresh [| 1.; 2. |])))
  in
  check ~msg:"an operation" (fun c x -> Nx.add x c);
  check ~msg:"grad" (fun c x -> Rune.grad' (fun y -> Nx.sum (Nx.mul y c)) x);
  check ~msg:"jvp" (fun c x -> snd (Rune.jvp' (fun y -> Nx.mul y c) x x));
  check ~msg:"vmap" (fun c x ->
      Rune.vmap' (fun r -> Nx.add r c) (Nx.stack [ x; x ]));
  check ~msg:"a scan's step" (fun c x ->
      fst
        (Rune.scan'
           (fun carry row -> (Nx.add carry (Nx.mul row c), carry))
           ~init:x (Nx.stack [ x; x ])));
  check ~msg:"a branch" (fun c x ->
      Rune.cond' yes (fun () -> Nx.add x c) (fun () -> x));
  let late c x =
    let y = Nx.add x c in
    ignore (Nx.donate c);
    y
  in
  equal ~msg:"Rune.jit" bits_t
    (bits (fresh [| 11.; 22. |]))
    (bits
       (Rune.jit T.(tensor @-> returns tensor)
          (late (fresh [| 10.; 20. |]))
          (fresh [| 1.; 2. |])))

(* A constant its caller donates after a call is the one the call read: a call
   of the same key at a new layout compiles the program again over it, and a
   new shape retraces, reading the dead constant as eager computation does. *)
let test_donated_after_call () =
  Compiled.here ();
  let column () =
    Nx.slice [ Nx.A; Nx.I 0 ] (Nx.create f32 [| 2; 2 |] [| 1.; 2.; 3.; 4. |])
  in
  let c = fresh [| 10.; 20. |] in
  let g = Rune.jit' (fun x -> Nx.add x c) in
  equal ~msg:"the first call" bits_t
    (bits (fresh [| 11.; 22. |]))
    (bits (g (fresh [| 1.; 2. |])));
  ignore (Nx.donate c);
  equal ~msg:"a strided argument" bits_t
    (bits (fresh [| 11.; 23. |]))
    (bits (g (column ())));
  invalid ~sub:"Nx.add: float32 [2] was donated" (fun () ->
      g (Nx.zeros f32 [| 3; 2 |]));
  (* A capture of a loop's step: carry plus each row times [c], twice. *)
  let c = fresh [| 10.; 20. |] in
  let g =
    Rune.jit' (fun x ->
        fst
          (Rune.scan'
             (fun carry row -> (Nx.add carry (Nx.mul row c), carry))
             ~init:x (Nx.stack [ x; x ])))
  in
  equal ~msg:"a step, the first call" bits_t
    (bits (fresh [| 21.; 41. |]))
    (bits (g (fresh [| 1.; 1. |])));
  ignore (Nx.donate c);
  equal ~msg:"a step, a strided argument" bits_t
    (bits (fresh [| 21.; 123. |]))
    (bits (g (column ())))

(* A capture the function reads, donates and then meets again other than by an
   operation, as a result or a loop's init, raises as a read of it does, naming
   the entry point that meets it. *)
let test_met_again () =
  let donated ~msg f =
    let sub = "float32 [2] was donated" in
    raises_match ~msg
      (fun e ->
        match e with
        | Invalid_argument m -> String.ends_with ~suffix:sub m
        | _ -> false)
      f
  in
  let init c x =
    let y = Nx.add x c in
    ignore (Nx.donate c);
    let r, _ =
      Rune.scan'
        (fun carry row -> (Nx.add carry row, carry))
        ~init:c (Nx.stack [ x; x ])
    in
    Nx.add y r
  in
  donated ~msg:"eager" (fun () ->
      init (fresh [| 10.; 20. |]) (fresh [| 1.; 2. |]));
  invalid ~sub:"Rune.scan': float32 [2] was donated" (fun () ->
      Rune.jit' (init (fresh [| 10.; 20. |])) (fresh [| 1.; 2. |]));
  let returned c x =
    let y = Nx.add x c in
    ignore (Nx.donate c);
    (y, c)
  in
  invalid ~sub:"Rune.jit: float32 [2] was donated" (fun () ->
      Rune.jit
        T.(tensor @-> returns (pair tensor tensor))
        (returned (fresh [| 10.; 20. |]))
        (fresh [| 1.; 2. |]))

let test_lending () =
  let xs = [| 1.; -0.; 2.5; Float.infinity |] in
  let check ~msg ~lent f =
    let expected = bits (f (fresh xs)) in
    let x = fresh xs in
    let took, y = in_place (Rune.jit' f) x in
    equal ~msg bits_t expected (bits y);
    takes ~msg:(msg ^ ": in place") lent took;
    dead x
  in
  check ~msg:"an elementwise result" ~lent:true (fun x -> Nx.neg (Nx.mul x x));
  check ~msg:"the argument itself" ~lent:true (fun x -> x);
  (* A read at its own index lends, whatever else of the argument the result
     reads: its maximum, which another kernel computes first, or its reversal,
     which the result's own kernel reads. *)
  check ~msg:"a result that reads the argument at other indices too" ~lent:true
    (fun x -> Nx.sub x (Nx.max x));
  check ~msg:"a result that reads the argument reversed too" ~lent:true
    (fun x -> Nx.add x (Nx.flip x));
  check ~msg:"a reversed result" ~lent:false (fun x -> Nx.flip x);
  (* A move that adds or drops axes of one element keeps C order, so an
     elementwise result over it reads the argument at its own index. *)
  let row xs = Nx.create f32 [| 1; Array.length xs |] xs in
  let check_row ~msg f =
    let expected = bits (f (row xs)) in
    let x = row xs in
    let took, y = in_place (Rune.jit' f) x in
    equal ~msg bits_t expected (bits y);
    takes ~msg:(msg ^ ": in place") true took;
    dead x
  in
  check_row ~msg:"over a squeeze" (fun x -> Nx.neg (Nx.squeeze ~axes:[ 0 ] x));
  check_row ~msg:"over a get" (fun x -> Nx.neg (Nx.get [ 0 ] x));
  check_row ~msg:"over an unsqueeze" (fun x ->
      Nx.neg (Nx.unsqueeze ~axes:[ 0 ] x));
  (* A broadcast of the first row of memory it owns, of as many elements as
     the result: a result written there would store every row into that
     row, so it lends nothing. *)
  let wide () =
    let a =
      Nx_array.of_array Nx_array.Dtype.Float32 [| 12 |]
        (Array.init 12 (fun i -> Float.of_int ((i mod 4) + 1)))
    in
    let first = { Nx_array.Move.start = 0; count = 4; step = 1 } in
    let row = Nx_array.move (Slice [| first |]) a in
    let w = Nx_array.move (Broadcast [| 3; 4 |]) (Option.get row) in
    Nx.Repr.unsafe_of_array Nx.Host.v (Option.get w)
  in
  let set_row w = Nx.set Nx.[ L [ 1 ] ] (Nx.full f32 [| 4 |] 9.) w in
  let took, y = in_place (Rune.jit' set_row) (wide ()) in
  equal ~msg:"a broadcast argument" bits_t (bits (set_row (wide ()))) (bits y);
  takes ~msg:"a broadcast argument: in place" false took;
  let pair = T.(tensor @-> returns (pair tensor tensor)) in
  let g = Rune.jit pair (fun x -> (Nx.neg x, Nx.add x x)) in
  let x = fresh xs in
  let b = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let y, z = g (Nx.donate x) in
  let memory v = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" v)) in
  equal ~msg:"two results that read it: one in place" int 1
    (List.length
       (List.filter (fun r -> Rig.Buffer.overlaps b (memory r)) [ y; z ]));
  equal bits_t (bits (Nx.neg (fresh xs))) (bits y);
  equal bits_t (bits (Nx.add (fresh xs) (fresh xs))) (bits z)

(* A donor whose memory another value reads lends nothing: the call computes
   into fresh memory, and the reader keeps its values. *)
let test_shared () =
  let x = fresh [| 1.; 2. |] in
  let view = Nx.reshape [| 2; 1 |] x in
  ignore (Nx.Repr.array ~by:"test" view);
  let took, y = in_place (Rune.jit' (fun x -> Nx.neg x)) x in
  takes ~msg:"in place" false took;
  equal bits_t (bits (fresh [| -1.; -2. |])) (bits y);
  equal ~msg:"the reader" bits_t
    (bits (Nx.create f32 [| 2; 1 |] [| 1.; 2. |]))
    (bits view)

(* An evaluated program, here with a check over values cut across two
   devices, consumes its donated arguments and gives eager's values, and so
   does a compiled program over such values, whose pieces lend their
   devices' memory. *)
let test_evaluated_donation () =
  Compiled.here ();
  let at w () = Nx.place (on w) (v [| 1.; 2.; -0.; 4. |]) in
  let f x =
    declining (fun r -> Nx.less_s r 10.) x;
    Nx.mul x x
  in
  let expected = bits (f (at Cut ())) in
  let d = at Cut () in
  let before = Rune.evaluations () in
  let y = Rune.jit' f (Nx.donate d) in
  greater ~msg:"evaluated" int ~than:before (Rune.evaluations ());
  equal bits_t expected (bits y);
  dead d;
  let g x = Nx.mul x x in
  let d = at Cut () in
  let before = Rune.evaluations () in
  let y = Rune.jit' g (Nx.donate d) in
  Compiled.here ();
  equal ~msg:"donated over two devices, compiled" int 0
    (Rune.evaluations () - before);
  equal bits_t expected (bits y);
  equal ~msg:"placement" (placement_t ()) (Nx.placement y) (on Cut);
  dead d;
  let before = Rune.evaluations () in
  let y = Rune.jit' g (at Cut ()) in
  Compiled.here ();
  equal ~msg:"undonated over two devices, compiled" int 0
    (Rune.evaluations () - before);
  equal bits_t expected (bits y)

(* An evaluated program gives a donated argument of no elements, and a value
   of no elements an operation made, to the operation that reads it last, here
   a place where it lies, whose result keeps that memory of no bytes. *)
let test_evaluated_empty_placed () =
  let p = on (Device 0) in
  let placed f =
    Rune.jit
      T.(pair tensor tensor @-> returns tensor)
      (fun (a, x) ->
        declining Nx.isfinite (Nx.sum a);
        Nx.place p (f x))
  in
  let check ~msg f =
    let a = Nx.place p (v [| 1.; 2. |]) in
    let x = Nx.add_s (Nx.zeros_at p f32 [| 0 |]) 1. in
    let before = Rune.evaluations () in
    let y = placed f (a, Nx.donate x) in
    greater ~msg:(msg ^ ": evaluated") int ~than:before (Rune.evaluations ());
    equal ~msg (array float_exact) [||] (Nx.to_array y)
  in
  check ~msg:"the argument" Fun.id;
  check ~msg:"a value an operation made" (fun x -> Nx.add_s x 1.)

(* A repeated result of an evaluated call takes its donor's allocation once,
   even when the allocation has no bytes. The check on another set makes the
   compiler decline the call. *)
let test_empty_donor () =
  let two = T.(pair tensor tensor) in
  let f =
    Rune.jit
      T.(two @-> returns two)
      (fun (a, x) ->
        let flags = Nx.place (on (Device 0)) (Nx.isfinite (Nx.sum a)) in
        Nx.check T.tensor flags flags (fun _ _ -> Exit);
        let y = Nx.neg x in
        (y, y))
  in
  let buffer x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let x = fresh [||] in
  let b = buffer x and before = Rune.evaluations () in
  let y, z = f (v [| 1. |], Nx.donate x) in
  greater ~msg:"evaluated" int ~than:before (Rune.evaluations ());
  equal ~msg:"results over the donor" (pair bool bool) (true, false)
    ( Rig.Buffer.same_allocation b (buffer y),
      Rig.Buffer.same_allocation b (buffer z) )

type donation_case =
  | Donation_case :
      (float, 's) Nx.dtype * int array * Operand.t * Operand.t * Expr.t
      -> donation_case

let pp_donation ppf (Donation_case (dt, s, x, y, e)) =
  Format.fprintf ppf "%a %a, x %a, y %a: %a" Nx.pp_dtype dt pp_shape s pp_view
    x.view pp_view y.view Expr.pp e

let donation_cases =
  let open Gen in
  (let* s = shape in
   let* e = Expr.gen ~rank:(Array.length s) in
   let* x = draw s and+ y = draw s in
   let+ wide = bool in
   let e = Expr.exact e in
   if wide then Donation_case (f64, s, x, y, e)
   else Donation_case (f32, s, x, y, e))
  |> with_pp pp_donation

(* A result that takes the argument's memory, and one that reads it along an
   axis and so does not. *)
let donation_examples =
  let plain = { view = Plain; values = [| F 1.; F (-0.); F 2.5 |] } in
  [
    Donation_case (f32, [| 3 |], plain, plain, Expr.(Un (Neg, Bin (Mul, X, Y))));
    Donation_case
      (f32, [| 3 |], plain, plain, Expr.(Bin (Sub, X, Un (Max 0, X))));
  ]

(* Whether a donor of [o]'s view lends nothing, as off 16 bytes or out of C
   order. A view of one element is in C order whatever its strides. *)
let lends_nothing (type s) (dt : (float, s) Nx.dtype) s (o : Operand.t) =
  let n = numel s in
  let wide_axes = Array.fold_left (fun k d -> if d > 1 then k + 1 else k) 0 s in
  match o.view with
  | Plain -> false
  | Flipped | Strided -> n > 1
  | Broadcast -> n > 1 && s.(0) > 1
  | Permuted -> wide_axes > 1
  | Offset k -> n > 0 && k * Nx.Dtype.bits dt / 8 mod 16 <> 0

(* A call over a donated argument gives the bits of one over the argument kept,
   whether its result took the argument's memory or not. *)
let donation (Donation_case (dt, s, xo, yo, e)) =
  let f (x, y) = Expr.eval x y e in
  let eager = outcome (fun () -> bits (f (make dt s xo, make dt s yo))) in
  let x = make dt s xo and y = make dt s yo in
  let memory =
    if numel s = 0 then None
    else Some (Nx.Repr.read ~by:"test" x Nx_array.buffer)
  in
  cover "a zero-size shape" (numel s = 0);
  cover "a view operand" (xo.view <> Plain);
  cover "a donor that lends nothing" (lends_nothing dt s xo);
  Batch.check ~alone:(refused eager)
    (Batch.call T.(pair tensor tensor) (Nx.donate x, y) T.tensor f Fun.id)
    (fun r ->
      let result = match r () with r -> Some r | exception _ -> None in
      (* The argument's buffer and the result's, where both have one. *)
      let buffers =
        match (memory, result) with
        | Some b, Some r ->
            Option.map
              (fun a -> (b, Nx_array.buffer a))
              (Nx.Repr.array ~by:"test" r)
        | _ -> None
      in
      let took =
        match buffers with
        | Some (b, a) -> Rig.Buffer.overlaps b a
        | None -> false
      in
      if lends_nothing dt s xo then
        Option.iter (takes ~msg:"a view donor lends nothing" false) buffers;
      cover "the result takes the argument's memory" took;
      cover "the result is fresh" (Option.is_some result && not took);
      equal (outcome_t bits_t) eager (outcome (fun () -> bits (r ()))))

(* A case draws four calls, which compile to one program. *)
let law_donation cs =
  Compiled.here ();
  Batch.checks (List.map donation cs)

(* An update of a donated matrix [x] in some of its places, [x] kept or another
   value put in the others. It reads a row [c], and [b], which a reduction of
   each row of [x] reads along a third axis. *)
type places = Flagged | In_row of int | In_column of int | Below_diagonal
type written = Largest | Total | Polynomial | Scaled | One

type update_case =
  | Update_case : {
      dt : ('v, 's) Nx.dtype;
      of_int : int -> 'v;
      rows : int;
      columns : int;
      terms : int;
      places : places;
      written : written;
      others : written option;
      flags : bool array;
      seed : int;
    }
      -> update_case

let pp_update_case ppf (Update_case c) =
  let written = function
    | Largest -> "largest"
    | Total -> "total"
    | Polynomial -> "polynomial"
    | Scaled -> "scaled"
    | One -> "1"
  in
  let places ppf = function
    | Flagged ->
        Array.iteri (fun i f -> if f then Format.fprintf ppf " %d" i) c.flags
    | In_row k -> Format.fprintf ppf " %d alone" k
    | In_column k -> Format.fprintf ppf "s, column %d" k
    | Below_diagonal -> Format.fprintf ppf "s, below the diagonal"
  in
  Format.fprintf ppf "%a %d x %d by %d, seed %d: %s at row%a, %s elsewhere"
    Nx.pp_dtype c.dt c.rows c.columns c.terms c.seed (written c.written) places
    c.places
    (Option.fold c.others ~none:"x" ~some:written)

let update_cases =
  let open Gen in
  let values = [ Largest; Total; Polynomial; Scaled; One ] in
  let case dt of_int =
    let* rows = int_range 1 5 in
    let+ columns = of_list [ 1; 2; 3; 7; 8; 9; 16; 17; 33 ]
    and+ terms = of_list [ 4; 40; 64 ]
    and+ places =
      frequency
        [
          (3, constant Flagged);
          (1, map (fun k -> In_row k) (int_range 0 (rows - 1)));
          (1, map (fun k -> In_column k) (int_range 0 2));
          (1, constant Below_diagonal);
        ]
    and+ written = of_list values
    and+ others = option (of_list values)
    and+ flags = array ~size:(constant rows) bool
    and+ seed = int_range 0 100 in
    Update_case
      { dt; of_int; rows; columns; terms; places; written; others; flags; seed }
  in
  one_of
    [
      case Nx.int8 Fun.id;
      case Nx.int32 Int32.of_int;
      case Nx.int64 Int64.of_int;
      case Nx.float32 Float.of_int;
    ]
  |> with_pp pp_update_case

(* Small integers, which no order of a float's sum rounds. *)
let updated
    (Update_case { dt; of_int; rows; columns; terms; flags; seed; _ } as case) =
  let (Update_case { places; written; others; _ }) = case in
  let drawn k shape =
    Nx.init dt shape (fun i ->
        let h = Array.fold_left (fun h i -> (31 * h) + i + 7) (seed + k) i in
        of_int (h * 7919 mod 5))
  in
  let x = drawn 1 [| rows; columns |]
  and b = drawn 2 [| rows; columns; terms |]
  and c = drawn 3 [| 1; columns |]
  and flag = Nx.create Nx.bool [| rows; 1 |] flags in
  let i () = Nx.reshape [| rows; 1 |] (Nx.arange Nx.int32 0 rows 1)
  and j () = Nx.reshape [| 1; columns |] (Nx.arange Nx.int32 0 columns 1) in
  let f ((x, b), (c, flag)) =
    let value = function
      | Largest -> Nx.max ~axes:[ 2 ] b
      | Total ->
          Nx.sum ~axes:[ 2 ] (Nx.mul (Nx.reshape [| rows; columns; 1 |] x) b)
      | Polynomial ->
          let step v k = Nx.add_s (Nx.mul v c) (of_int k) in
          List.fold_left step x [ 1; 0; 2; 0; 1; 0; 3 ]
      | Scaled -> Nx.add_s (Nx.mul x c) (of_int 1)
      | One -> Nx.ones_like x
    in
    let here =
      match places with
      | Flagged -> flag
      | In_row k -> Nx.equal_s (i ()) (Int32.of_int k)
      | In_column k -> Nx.equal_s (j ()) (Int32.of_int k)
      | Below_diagonal -> Nx.less (j ()) (i ())
    in
    let here = Nx.broadcast_to [| rows; columns |] here in
    Nx.where here (value written) (Option.fold others ~none:x ~some:value)
  in
  let eager = codes (f ((x, b), (c, flag))) in
  cover "rows that keep x" (Option.is_none others);
  cover "one value for both" (others = Some written);
  Batch.check
    (Batch.call
       T.(pair (pair tensor tensor) (pair tensor tensor))
       ((Nx.donate (Nx.copy x), b), (c, flag))
       T.tensor f Fun.id)
    (fun r -> equal codes_t eager (codes (r ())))

(* In tolk's own instructions where it has the host's: Clang 19 leaves out, at
   -O1, a store of 2 of 10 lanes of bytes that are constants in some rows. *)
let law_updates cs =
  under true @@ fun () ->
  Compiled.here ();
  Batch.checks (List.map updated cs)

(* Two donated leaves [(w, v)] and two results: [v' = e1 (w, v)], and [w' = e2
   (w, v')] where [through], reading the leaf [v] through [v']'s memory, or [e2
   (w, v)] apart, in the order [(w', v')], or [(v', w')] where [swap]; and a
   third result [e3 (w', v')], which reads both. *)
type state_case =
  | State_case : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      w : Operand.t;
      v : Operand.t;
      e1 : Expr.t;
      e2 : Expr.t;
      e3 : Expr.t;
      through : bool;
      swap : bool;
    }
      -> state_case

let pp_state ppf (State_case c) =
  Format.fprintf ppf "%a %a, w %a, v %a: v' = %a, w' = %a over %s, %a%s"
    Nx.pp_dtype c.dt pp_shape c.s pp_view c.w.view pp_view c.v.view Expr.pp c.e1
    Expr.pp c.e2
    (if c.through then "v'" else "v")
    Expr.pp c.e3
    (if c.swap then ", (v', w')" else "")

let rec reduces = function
  | Expr.Un (Max _, _) -> true
  | Un (_, e) -> reduces e
  | Bin (_, a, b) -> reduces a || reduces b
  | X | Y | K _ -> false

(* [o] made plain, its elements repeated to fill shape [s]. *)
let plain s (o : Operand.t) =
  let n = numel s and m = Array.length o.values in
  { view = Plain; values = Array.init n (fun i -> o.values.(i mod m)) }

(* A read of [x] along axis [a], at other indices than its own: a maximum, a
   minimum or a reversal. *)
let across a =
  Gen.of_list
    Expr.
      [
        Un (Max a, X);
        Un (Neg, Un (Max a, Un (Neg, X)));
        Un (Max a, Bin (Minimum, X, Y));
        Un (Flip a, X);
      ]

(* At a shape of an element and an axis, a step whose third result reads a
   lent result's store over a leaf that another result reads as it was: [v']
   is pointwise over a plain [w], so it takes [w]'s memory; [w'] reads [w] at
   its own index and at others, so it does not, and [v] apart from [v']; and
   [w'] and the third, which reads [v'], share a product by a constant. *)
let overwritten s =
  let open Gen in
  (* Half the reads are along a unit axis where one exists, which a kernel
     need not reduce. *)
  let axes = List.init (Array.length s) Fun.id in
  let units = List.filter (fun a -> s.(a) = 1) axes in
  let* a =
    if units = [] then of_list axes
    else frequency [ (1, of_list axes); (1, of_list units) ]
  in
  let* r = across a in
  let* u = of_list Expr.[ Neg; Abs; Square ]
  and+ b = of_list Expr.[ Add; Sub; Mul; Minimum; Maximum ] in
  let* e2 = Expr.gen ~rank:(Array.length s)
  and+ e3 = Expr.gen ~rank:(Array.length s) in
  let+ w = map (plain s) (draw s) in
  let twice e = Expr.(Bin (Mul, e, K (F 2.))) in
  Expr.
    ( w,
      Bin (b, Un (u, X), Y),
      twice (Bin (Add, Bin (Add, e2, X), r)),
      twice (Bin (Add, e3, Y)),
      false )

(* Half the steps of an element and an axis are [overwritten]'s. *)
let state_cases =
  let open Gen in
  (let* s = shape in
   let rank = Array.length s in
   let any =
     let* e1 = Expr.gen ~rank
     and+ e2 = Expr.gen ~rank
     and+ e3 = Expr.gen ~rank in
     let+ w = draw s and+ through = bool in
     (w, e1, e2, e3, through)
   in
   let* w, e1, e2, e3, through =
     if rank = 0 || numel s = 0 then any
     else frequency [ (1, any); (1, overwritten s) ]
   in
   let* v = draw s in
   let+ swap = bool and+ wide = bool in
   let e1 = Expr.exact e1 and e2 = Expr.exact e2 and e3 = Expr.exact e3 in
   if wide then State_case { dt = f64; s; w; v; e1; e2; e3; through; swap }
   else State_case { dt = f32; s; w; v; e1; e2; e3; through; swap })
  |> with_pp pp_state

let state_step (State_case c) w v =
  let v' = Expr.eval w v c.e1 in
  let w' = Expr.eval w (if c.through then v' else v) c.e2 in
  let third = Expr.eval w' v' c.e3 in
  if c.swap then (v', (w', third)) else (w', (v', third))

(* Steps whose third result reads a lent result beside a reduction over a
   leaf: it reads the stored result, never the leaf overwritten. *)
let pinned_states =
  let zeros n = Array.make n (F 0.) in
  let s = [| 1; 2 |] in
  Expr.
    [
      State_case
        {
          dt = f32;
          s;
          w = { view = Plain; values = zeros 2 };
          v = { view = Offset 1; values = zeros 3 };
          e1 = Un (Neg, Bin (Add, X, X));
          e2 =
            Bin
              ( Add,
                Bin
                  ( Add,
                    Bin (Add, Un (Neg, Un (Neg, Y)), X),
                    Un (Max 0, Bin (Add, Y, Bin (Add, Y, K (F 0.)))) ),
                Un
                  ( Neg,
                    Bin
                      ( Add,
                        Bin (Add, Un (Neg, Y), Un (Abs, X)),
                        Bin (Add, Bin (Add, X, Y), Bin (Add, Y, X)) ) ) );
          e3 = Un (Neg, Y);
          through = false;
          swap = true;
        };
      State_case
        {
          dt = f32;
          s;
          w = { view = Plain; values = zeros 2 };
          v = { view = Plain; values = [| F 0.; F 1. |] };
          e1 = Bin (Add, X, Un (Neg, Bin (Add, Y, Y)));
          e2 =
            Bin
              ( Add,
                Un (Neg, Bin (Add, Un (Recip, Bin (Add, Y, Y)), Y)),
                Un (Max 0, Un (Max 0, Bin (Add, Un (Neg, Y), Un (Neg, X)))) );
          e3 = Bin (Sub, K (F 0.), Un (Neg, Un (Neg, Un (Max 0, Y))));
          through = false;
          swap = false;
        };
    ]

let state_examples =
  let plain = { view = Plain; values = [| F 1.; F (-0.); F 2.5; F (-3.) |] } in
  let case ?(through = true) ?(swap = false) ?(e3 = Expr.(Bin (Add, X, Y))) e1
      e2 =
    State_case
      { dt = f32; s = [| 4 |]; w = plain; v = plain; e1; e2; e3; through; swap }
  in
  Expr.
    [
      (* A momentum step, in either order. *)
      case
        (Bin
           ( Add,
             Bin (Mul, Y, K (F 0.5)),
             Bin (Mul, Bin (Sub, X, K (F 2.)), K (F 2.)) ))
        (Bin (Sub, X, Bin (Mul, Y, K (F 0.5))));
      case ~swap:true
        (Bin
           ( Add,
             Bin (Mul, Y, K (F 0.5)),
             Bin (Mul, Bin (Sub, X, K (F 2.)), K (F 2.)) ))
        (Bin (Sub, X, Bin (Mul, Y, K (F 0.5))));
      (* Results that read each other's leaf before their stores. *)
      case ~through:false (Bin (Add, X, Y)) (Bin (Sub, Y, X));
      (* A leaf returned as it is. *)
      case (Bin (Add, Y, K (F 1.))) X;
      case ~swap:true (Bin (Add, Y, K (F 1.))) (Bin (Mul, X, Y));
    ]
  @ pinned_states

(* A step over two donated leaves gives the bits of one over the leaves kept,
   whichever results take their memory. *)
let states (State_case c as case) =
  let two = T.(pair tensor tensor) in
  let step (w, v) = state_step case w v in
  let make () = (make c.dt c.s c.w, make c.dt c.s c.v) in
  let both (a, (b, d)) = (bits a, (bits b, bits d)) in
  let t = outcome_t Testable.(pair bits_t (pair bits_t bits_t)) in
  let eager = outcome (fun () -> both (step (make ()))) in
  let w, v = make () in
  let memory x =
    if numel c.s = 0 then None
    else Some (Nx.Repr.read ~by:"test" x Nx_array.buffer)
  in
  let leaves = List.filter_map memory [ w; v ] in
  let lent x =
    match Nx.Repr.array ~by:"test" x with
    | Some a ->
        List.exists (fun b -> Rig.Buffer.overlaps b (Nx_array.buffer a)) leaves
    | None -> false
  in
  cover "a zero-size shape" (numel c.s = 0);
  cover "a view operand" (c.w.view <> Plain || c.v.view <> Plain);
  cover "an offset operand" (offset c.w || offset c.v);
  cover "a permuted operand" (c.w.view = Permuted || c.v.view = Permuted);
  (* The call compiles, a cycle of stores included, as {!Batch.checks}
     checks. *)
  Batch.check ~alone:(refused eager)
    (Batch.call two (Nx.donate w, Nx.donate v) T.(pair tensor two) step Fun.id)
    (fun r ->
      let took =
        match r () with a, (b, _) -> [ lent a; lent b ] | exception _ -> []
      in
      cover "both results take a leaf's memory" (took = [ true; true ]);
      cover "one result takes a leaf's memory"
        (took = [ true; false ] || took = [ false; true ]);
      cover "a reduction beside a result that takes a leaf's memory"
        (reduces c.e2 && List.mem true took);
      equal t eager (outcome (fun () -> both (r ()))))

(* A case draws four steps, which compile to one program. *)
let law_states cs =
  Compiled.here ();
  Batch.checks (List.map states cs)

(* A momentum step's results each take a leaf's memory, call after call: the
   parameters' update reads the velocity's from where it was stored, whatever
   the order of the results, at every dtype. Where each result reads the other's
   leaf before its store, no order of the stores holds both: one leaf is copied
   before its store, and each result still takes a leaf's memory. [run ~msg
   ~start ~same step lends] runs [step] compiled over the donated leaves [start
   ()] three times against eager, [same] its results' equality, and [lends]
   whether each result took a leaf's memory. *)
let test_states () =
  Compiled.here ();
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let run ~msg ~start ~same step lends =
    let two = T.(pair tensor tensor) in
    let g = Rune.jit T.(two @-> returns two) step in
    let compiled = ref (start ()) and eager = ref (start ()) in
    for _ = 1 to 3 do
      let leaves = [ address (fst !compiled); address (snd !compiled) ] in
      compiled := g (Nx.donate (fst !compiled), Nx.donate (snd !compiled));
      eager := step !eager;
      (* The leaf whose memory each result takes, if any. *)
      let took x =
        List.find_opt (fun b -> Rig.Buffer.overlaps b (address x)) leaves
      in
      let lent l x = if l then Some (address x) else None in
      let first, second = lends in
      let leaf = Testable.option memory_t in
      equal
        ~msg:(msg ^ ": the first in place")
        leaf
        (lent first (fst !compiled))
        (took (fst !compiled));
      equal
        ~msg:(msg ^ ": the second in place")
        leaf
        (lent second (snd !compiled))
        (took (snd !compiled));
      same (fst !eager) (fst !compiled);
      same (snd !eager) (snd !compiled)
    done
  in
  let floats ~msg a b = equal ~msg bits_t (bits a) (bits b) in
  let start () =
    (fresh [| 1.; -0.; 2.5; -3. |], fresh [| 0.5; 2.; -1.; 4. |])
  in
  let x = fresh [| 0.25; 1.; -2.; 3. |] in
  let momentum (w, v) =
    let v = Nx.add (Nx.mul_s v 0.9) (Nx.mul_s (Nx.sub w x) 2.) in
    (Nx.sub w (Nx.mul_s v 0.1), v)
  in
  let run_f ~msg = run ~msg ~start ~same:(floats ~msg) in
  run_f ~msg:"leaves updated apart"
    (fun (w, v) -> (Nx.add_s w 1., Nx.add_s v 1.))
    (true, true);
  run_f ~msg:"a momentum step" momentum (true, true);
  run_f ~msg:"a momentum step, the velocity first"
    (fun s ->
      let w, v = momentum s in
      (v, w))
    (true, true);
  run_f ~msg:"a cycle" (fun (a, b) -> (Nx.add a b, Nx.sub b a)) (true, true);
  (* Sub-byte and complex leaves, stored and read back. *)
  let ints = Nx.create Nx.int4 [| 5 |] in
  run ~msg:"int4"
    ~start:(fun () -> (ints [| 7; -8; 0; 3; -1 |], ints [| 1; 2; -3; 4; 0 |]))
    ~same:(fun a b ->
      equal ~msg:"int4" (array int) (Nx.to_array a) (Nx.to_array b))
    (fun (w, v) ->
      let v = Nx.add v (Nx.sub w (Nx.ones_like w)) in
      (Nx.sub w v, v))
    (true, true);
  let complex re =
    Nx.create Nx.complex64 [| 3 |]
      (Array.map (fun r -> { Complex.re = r; im = -.r }) re)
  in
  (* Read through a copy: a view of the result would share the memory the next
     call takes. *)
  let parts ~msg a b =
    let b = Nx.copy b in
    floats ~msg (Nx.real f32 a) (Nx.real f32 b);
    floats ~msg (Nx.imag f32 a) (Nx.imag f32 b)
  in
  run ~msg:"complex64"
    ~start:(fun () -> (complex [| 1.; -0.; 2.5 |], complex [| 0.5; 2.; -1. |]))
    ~same:(parts ~msg:"complex64")
    (fun (w, v) ->
      let v = Nx.add v (Nx.sub w (Nx.ones_like w)) in
      (Nx.sub w v, v))
    (true, true)

(* A result that takes no leaf's memory reads a lent result from its store: a
   loop over a lent result runs once, and a scatter into a donated pool lends it
   while another result reads the pool's new value. Each call compiles and gives
   eager's values. *)
let test_readers () =
  Compiled.here ();
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let rows = Nx.reshape [| 2; 3 |] (fresh [| 0.5; -2.; 1.5; 0.25; 3.; -1. |]) in
  let f (w, a) =
    let w' = Nx.add_s w 1. in
    let c, _ =
      Rune.scan T.tensor T.tensor T.unit
        (fun c r -> (Nx.mul c r, ()))
        ~init:w' rows
    in
    (w', (Nx.add a c, c))
  in
  let two = T.(pair tensor tensor) in
  let g = Rune.jit T.(two @-> returns (pair tensor two)) f in
  let start () = (fresh [| 1.; -0.; 2.5 |], fresh [| 0.5; 2.; -1. |]) in
  let ew, (ea, ec) = f (start ()) in
  let w, a = start () in
  let bw = address w and ba = address a in
  let calls = Rune.evaluations () in
  let w', (a', c) = g (Nx.donate w, Nx.donate a) in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
  equal ~msg:"the weight in place" memory_t bw (address w');
  equal ~msg:"the accumulator in place" memory_t ba (address a');
  equal bits_t (bits ew) (bits w');
  equal bits_t (bits ea) (bits a');
  equal bits_t (bits ec) (bits c);
  let p = Nx.create Nx.int64 [| 2 |] [| 2L; 0L |] in
  let u = fresh [| 9.; -0. |] in
  let step pool =
    let pool = Nx.scatter ~axis:0 p u pool in
    (pool, Nx.sum pool)
  in
  let h = Rune.jit T.(tensor @-> returns (pair tensor tensor)) step in
  let pool () = fresh [| 1.; 2.; 3. |] in
  let ep, es = step (pool ()) in
  let q = pool () in
  let bq = address q in
  let q', sum = h (Nx.donate q) in
  equal ~msg:"the pool in place" memory_t bq (address q');
  equal bits_t (bits ep) (bits q');
  equal bits_t (bits es) (bits sum);
  (* A loop's stop, a check, reads a lent result from its store and a leaf as it
     was: it would run between the two stores, after the parameters' and before
     the velocity's, which the parameters' reads. No order of the stores holds
     that, so a leaf is copied before its store, and both results take their
     leaves' memory. *)
  let step (w, v) =
    let v' = Nx.add_s v 1. in
    let w' = Nx.mul w v' in
    let until c = Nx.less (Nx.max c) (Nx.scalar f32 1e30) in
    ignore (Rune.iterate' ~max:3 ~until Nx.neg (Nx.add w' v));
    (w', v')
  in
  let k = Rune.jit T.(two @-> returns two) step in
  let ew, ev = step (start ()) in
  let w, v = start () in
  let bw = address w and bv = address v in
  let calls = Rune.evaluations () in
  let w', v' = k (Nx.donate w, Nx.donate v) in
  Compiled.here ();
  equal ~msg:"a loop's stop: compiled" int 0 (Rune.evaluations () - calls);
  equal ~msg:"a loop's stop: the parameters in place" memory_t bw (address w');
  equal ~msg:"a loop's stop: the velocity in place" memory_t bv (address v');
  equal bits_t (bits ew) (bits w');
  equal bits_t (bits ev) (bits v')

(* A value the program stores for several readers, as it stores [m], [x] times a
   mask, that a product and a sum read, is computed into the storage of a result
   that returns it, a donated argument's included: [m], returned beside the
   reversed [x], which reads [x] at other indices and takes no memory, and
   beside [m]'s sum, lies in [x]'s memory, and the reversal reads [x] as it was.
   So which result takes [x] changes no byte: [m] and [x + 1] take as much in
   either order. And donating [x] takes no more than keeping it, beside the
   product and beside [m] returned twice. Each call gives eager's values. *)
let test_lent_stage () =
  Compiled.here ();
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let x () = Nx.create f32 [| 64; 64 |] (Array.init 4096 Float.of_int) in
  let k = Nx.Rng.key 5 in
  let masked (k, x) =
    let mask = Nx.Rng.bernoulli ~key:k (Nx.full_like x 0.9) in
    let m = Nx.mul x (Nx.cast f32 mask) in
    (m, Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m))
  in
  let arg = T.(pair Nx.Rng.ptree tensor) in
  let two = T.(arg @-> returns (pair tensor tensor)) in
  let three = T.(arg @-> returns (triple tensor tensor tensor)) in
  let f (k, x) =
    let m, _ = masked (k, x) in
    (m, Nx.flip x, Nx.sum ~axes:[ 0 ] m)
  in
  let em, ef, es = f (k, x ()) in
  let x0 = x () in
  let b = address x0 in
  let m, r, s = Rune.jit three f (k, Nx.donate x0) in
  equal ~msg:"the mask in the argument's memory" memory_t b (address m);
  equal ~msg:"the mask" bits_t (bits em) (bits m);
  equal ~msg:"the argument as it was, reversed" bits_t (bits ef) (bits r);
  equal ~msg:"the mask's sum" bits_t (bits es) (bits s);
  let bytes s f ~donated =
    let x = if donated then Nx.donate (x ()) else x () in
    let on_host (r, _) = Rig.equal r Rig.host in
    snd (List.find on_host (Rune.footprint s f (k, x)))
  in
  let first (k, x) = (fst (masked (k, x)), Nx.add_s x 1.) in
  let second (k, x) = (Nx.add_s x 1., fst (masked (k, x))) in
  equal ~msg:"(m, x + 1) donated, as (x + 1, m)" int
    (bytes two second ~donated:true)
    (bytes two first ~donated:true);
  let twice (k, x) =
    let m, y = masked (k, x) in
    (m, m, y)
  in
  at_most ~msg:"(m, y) donated" int
    ~than:(bytes two masked ~donated:false)
    (bytes two masked ~donated:true);
  at_most ~msg:"(m, m, y) donated" int
    ~than:(bytes three twice ~donated:false)
    (bytes three twice ~donated:true)

(* A donated argument that a compiled remat's backward pass reads lends to a
   result that reads it at its own index: the backward pass reads it as it was,
   before the store over it. *)
let test_remat_lends () =
  Compiled.here ();
  let cube x = Nx.mul x (Nx.mul x x) in
  let r = Rune.remat T.(tensor @-> returns tensor) cube in
  let f x = (Nx.add_s x 1., Rune.grad' (fun x -> Nx.sum (r x)) x) in
  let g = Rune.jit T.(tensor @-> returns (pair tensor tensor)) f in
  let xs = [| 1.; -0.; 2.5; -3. |] in
  let ey, eg = f (fresh xs) in
  let x = fresh xs in
  let b = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let y, d = g (Nx.donate x) in
  Compiled.here ();
  equal ~msg:"in place" memory_t b (Nx.Repr.read ~by:"test" y Nx_array.buffer);
  equal bits_t (bits ey) (bits y);
  equal ~msg:"the gradient" bits_t (bits eg) (bits d)

(* A contraction reads its [init] at its own index and its operands along their
   contracted axes: an [init] lends, one that is also an operand included, and
   an operand that is no [init] does not. *)
let test_contract_init () =
  let p = Nx.Pattern.v "i j, j k -> i k | j" in
  let m () = Nx.create f32 [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
  let a = m () in
  let into w = Nx.contract ~init:w f32 p a a in
  let expected = bits (into (m ())) in
  let took, y = in_place (Rune.jit' into) (m ()) in
  equal bits_t expected (bits y);
  takes ~msg:"an init: in place" true took;
  let f x = Nx.contract ~init:x f32 p x x in
  let expected = bits (f (m ())) in
  let took, y = in_place (Rune.jit' f) (m ()) in
  equal bits_t expected (bits y);
  takes ~msg:"an init that is an operand: in place" true took;
  let f x = Nx.contract f32 p x x in
  let expected = bits (f (m ())) in
  let took, y = in_place (Rune.jit' f) (m ()) in
  equal bits_t expected (bits y);
  takes ~msg:"an operand that is no init: in place" false took

(* A scatter whose updates read its target takes the target's memory all the
   same: its kernel reads the target as it was. *)
let test_scatter_reads_target () =
  Compiled.here ();
  let p = Nx.create Nx.int64 [| 3 |] [| 4L; 0L; 2L |] in
  let x () = fresh [| 1.; -0.; 2.5; -3.; 0.5; 8. |] in
  let check ~msg f =
    let expected = bits (f (x ())) in
    let took, y = in_place (Rune.jit' f) (x ()) in
    equal ~msg bits_t expected (bits y);
    takes ~msg:(msg ^ ": in place") true took
  in
  let first x = Nx.slice [ R (0, 3) ] x in
  check ~msg:"updates that are the target's first elements" (fun x ->
      Nx.scatter ~axis:0 p (first x) x);
  check ~msg:"updates that are the target reversed" (fun x ->
      Nx.scatter ~axis:0 p (first (Nx.flip x)) x);
  check ~msg:"updates added, computed from the target" (fun x ->
      Nx.scatter ~combine:Add ~axis:0 p (Nx.mul_s (first (Nx.flip x)) 2.) x)

(* Lending over many leaves

   Steps over leaves of two sizes, some donated, at float32, bfloat16 or int32,
   on the host or cut along axis 0 across two software devices, where a reversed
   read goes through the whole placement. A result is a leaf, or a multiple of
   an argument the call keeps plus its reads of leaves: a leaf of its size at
   its own index, reversed, as its maximum, or at its own index and one of those
   two; a leaf of the other size as its maximum alone. On the host a result may
   also be a scatter into a leaf, of updates from the leaf or from a kept
   argument; a contraction whose [init] is a leaf, of the leaf or of a kept
   argument; or a loop that carries a leaf. Elements at bfloat16 and int32 are
   small integers, whose sums in a step stay exact. *)

type lent_read = Own | Own_flip | Own_max | Flip | Max

type lent_result =
  | Leaf of int
  | Reads of (int * lent_read) list
  | Scatter of int * bool * bool
      (** Into a leaf, of updates from that leaf where the first [bool], else
          from a kept argument, added where the second. *)
  | Contract of int * bool
      (** Of [init] a leaf, and of that leaf as an operand where [bool], else of
          a kept argument. *)
  | Loop of int  (** A loop of two trips that carries a leaf. *)

type lent_leaf = { wide : bool; donated : bool; operand : Operand.t }
type lent_dtype = F32 | Bf16 | I32

type lending = {
  n : int;  (** A leaf's elements, or half of them where it is wide. *)
  dtype : lent_dtype;
  cut : bool;  (** Whether every value is cut across two devices. *)
  leaves : lent_leaf array;
  results : (bool * lent_result) array;  (** Each result, and whether wide. *)
}

let pp_lending ppf c =
  let size wide = if wide then 2 * c.n else c.n in
  let read ppf (k, r) =
    let how =
      match r with
      | Own -> "own"
      | Own_flip -> "own+flip"
      | Own_max -> "own+max"
      | Flip -> "flip"
      | Max -> "max"
    in
    Format.fprintf ppf " + %s %d" how k
  in
  Format.fprintf ppf "%s%s; "
    (match c.dtype with
    | F32 -> "float32"
    | Bf16 -> "bfloat16"
    | I32 -> "int32")
    (if c.cut then " cut over two devices" else "");
  Array.iteri
    (fun k l ->
      Format.fprintf ppf "leaf %d: [%d] %a%s; " k (size l.wide) pp_view
        l.operand.view
        (if l.donated then " donated" else ""))
    c.leaves;
  let from b = if b then "it" else "x" in
  Array.iteri
    (fun j (wide, r) ->
      Format.fprintf ppf "result %d: [%d] " j (size wide);
      (match r with
      | Leaf k -> Format.fprintf ppf "leaf %d" k
      | Reads l ->
          Format.pp_print_string ppf "x";
          List.iter (read ppf) l
      | Scatter (k, it, add) ->
          Format.fprintf ppf "scatter into leaf %d, %s, from %s" k
            (if add then "added" else "set")
            (from it)
      | Contract (k, it) ->
          Format.fprintf ppf "contraction of init leaf %d, of %s" k (from it)
      | Loop k -> Format.fprintf ppf "loop over leaf %d" k);
      Format.pp_print_string ppf "; ")
    c.results

(* [lent_operand dtype view s at] is an operand of shape [s] in [view]: from the
   pool at float32, else small integers. *)
let lent_operand dtype view s at =
  let o = of_pool view s at in
  let small j _ = F (Float.of_int (((at + j) * 5 mod 17) - 8)) in
  match dtype with
  | F32 -> o
  | Bf16 | I32 -> { o with values = Array.mapi small o.values }

let lending_cases ~cuts ~sizes =
  let open Gen in
  let rec all = function
    | [] -> constant []
    | g :: gs ->
        let+ x = g and+ xs = all gs in
        x :: xs
  in
  (let* n = of_list sizes
   and+ a = int_range 1 4
   and+ r = int_range 1 4
   and+ dtype =
     frequency [ (3, constant F32); (1, constant Bf16); (1, constant I32) ]
   and+ cut = frequency [ (4, constant false); (1, constant true) ] in
   (* A cut gives each device a piece of at least one element. *)
   let cut = cuts && cut && n >= 2 in
   let leaf =
     let+ wide = bool
     and+ donated = frequency [ (5, constant true); (1, constant false) ]
     and+ at = int_range 0 (Array.length pool - 1)
     and+ view =
       frequency
         [
           (5, constant Plain);
           (1, of_list [ Flipped; Strided; Offset 1; Broadcast ]);
         ]
     in
     (* A view placed across devices is a plain value there. *)
     let view = if cut then Plain else view in
     let s = [| (if wide then 2 * n else n) |] in
     { wide; donated; operand = lent_operand dtype view s at }
   in
   (* A leaf in three is one no result reads. *)
   let* leaves = array ~size:(constant a) leaf
   and+ unread =
     array ~size:(constant a) (map (fun k -> k = 0) (int_range 0 2))
   in
   let ks = List.init a Fun.id in
   let read wide k =
     let how l = map (Option.map (fun r -> (k, r))) (of_list l) in
     if unread.(k) then constant None
     else if leaves.(k).wide <> wide then how [ None; None; None; Some Max ]
     else
       how
         [
           None;
           None;
           Some Own;
           Some Own;
           Some Own_flip;
           Some Own_max;
           Some Flip;
           Some Max;
         ]
   in
   let result =
     let* wide = bool in
     let reads =
       let+ l = all (List.map (read wide) ks) in
       (wide, Reads (List.filter_map Fun.id l))
     in
     let is k = leaves.(k).wide = wide && not unread.(k) in
     match List.filter is ks with
     | [] -> reads
     | own ->
         let leaf = map (fun k -> (wide, Leaf k)) (of_list own) in
         let built =
           let+ k = of_list own
           and+ kind = of_list [ 0; 1; 2 ]
           and+ it = bool
           and+ add = bool in
           match kind with
           | 0 -> (wide, Scatter (k, it, add))
           | 1 -> (wide, Contract (k, it))
           | _ -> (wide, Loop k)
         in
         frequency
           ([ (5, reads); (1, leaf) ] @ if cut then [] else [ (2, built) ])
   in
   let+ results = array ~size:(constant r) result in
   { n; dtype; cut; leaves; results })
  |> with_pp pp_lending

let contraction = Nx.Pattern.v "i j, j k -> i k | j"

let lending_step (type v s d) (dt : (v, s) Nx.dtype) (of_int : int -> v)
    ~(flip : (v, s, d) Nx.t -> (v, s, d) Nx.t) c
    (((x : (v, s, d) Nx.t), y), leaves) =
  let leaves = Array.of_list leaves in
  let size wide = if wide then 2 * c.n else c.n in
  let term (k, r) =
    let a = leaves.(k) in
    match r with
    | Own -> a
    | Own_flip -> Nx.add a (flip a)
    | Own_max -> Nx.add a (Nx.max a)
    | Flip -> flip a
    | Max -> Nx.max a
  in
  let first a = Nx.slice [ R (0, 1) ] a in
  let result j (wide, r) =
    let kept = if wide then y else x and s = size wide in
    match r with
    | Leaf k -> leaves.(k)
    | Reads l ->
        let base = Nx.mul_s kept (of_int (j + 2)) in
        List.fold_left (fun acc t -> Nx.add acc (term t)) base l
    | Scatter (k, it, add) ->
        let into = leaves.(k) in
        let at = [| Int64.of_int (s - 1); 0L |] in
        let p = Nx.place (Nx.placement into) (Nx.create Nx.int64 [| 2 |] at) in
        let u = first (if it then into else kept) in
        let combine : Nx.combine = if add then Add else Set in
        Nx.scatter ~combine ~axis:0 p u into
    | Contract (k, it) ->
        let column a = Nx.reshape [| s; 1 |] a in
        let one = Nx.ones_like (Nx.reshape [| 1; 1 |] (first kept)) in
        let a = if it then leaves.(k) else kept in
        Nx.reshape [| s |]
          (Nx.contract ~init:(column leaves.(k)) dt contraction (column a) one)
    | Loop k ->
        let row = Nx.reshape [| 1; s |] kept in
        fst
          (Rune.scan T.tensor T.tensor T.unit
             (fun c r -> (Nx.add c r, ()))
             ~init:leaves.(k)
             (Nx.concatenate ~axis:0 [ row; row ]))
  in
  Array.to_list (Array.mapi result c.results)

let lending_arguments dt c =
  let size wide = [| (if wide then 2 * c.n else c.n) |] in
  let kept wide =
    make dt (size wide) (lent_operand c.dtype Plain (size wide) 3)
  in
  let leaf l = make dt (size l.wide) l.operand in
  ((kept false, kept true), Array.to_list (Array.map leaf c.leaves))

let lending_fn dt of_int ~flip c =
  let leaves = T.(list tensor) in
  Rune.jit
    T.(pair (pair tensor tensor) leaves @-> returns leaves)
    (lending_step dt of_int ~flip c)

(* A run at a case's dtype and placement: [run dt of_int place flip], [of_int]
   making an element of [dt], [place] moving a value made on the host where the
   case's values lie, and [flip] reversing a value there. *)
type 'r lent_run = {
  run :
    'v 's 'd.
    ('v, 's) Nx.dtype ->
    (int -> 'v) ->
    (('v, 's, Nx.host) Nx.t -> ('v, 's, 'd) Nx.t) ->
    (('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t) ->
    'r;
}

let on_lending c k =
  (* A copy across the devices, whose memory nothing shares. *)
  let cut x = Nx.copy (Nx.place (on Cut) x) in
  let across x = Nx.place (on Cut) (Nx.flip (Nx.place Two.on x)) in
  match (c.dtype, c.cut) with
  | F32, false -> k.run f32 Float.of_int Fun.id Nx.flip
  | F32, true -> k.run f32 Float.of_int cut across
  | Bf16, false -> k.run Nx.bfloat16 Float.of_int Fun.id Nx.flip
  | Bf16, true -> k.run Nx.bfloat16 Float.of_int cut across
  | I32, false -> k.run Nx.int32 Int32.of_int Fun.id Nx.flip
  | I32, true -> k.run Nx.int32 Int32.of_int cut across

(* [lending_call g dt place c ~donate] is [g], {!lending_fn} of [c], over fresh
   arguments of [dt] that [place] places, the leaves [c] says donated where
   [donate]: each result's codes, and on the host the leaf whose memory it lies
   in, if any. A cut leaf's pieces have no address that leaves its memory
   unshared, so across devices no result names a leaf. *)
let lending_call g dt place c ~donate =
  let (x, y), leaves = lending_arguments dt c in
  let kept = (place x, place y) and leaves = List.map place leaves in
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let memory = if c.cut then [] else List.map address leaves in
  let give k a = if donate && c.leaves.(k).donated then Nx.donate a else a in
  let before = Rune.evaluations () in
  let results = g (kept, List.mapi give leaves) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  let leaf r =
    let m = address r in
    List.find_index (fun b -> Rig.Buffer.overlaps b m) memory
  in
  List.map (fun r -> (codes r, leaf r)) results

(* Whether result [r] reads leaf [k]. *)
let lent_reads k = function
  | Leaf l | Scatter (l, _, _) | Contract (l, _) | Loop l -> l = k
  | Reads l -> List.mem_assoc k l

(* [lending_pairs c] is, for each result, each leaf it may take and whether the
   pair is clean, as rune.mli's Donation section states both: a plain donated
   leaf of the result's size that the result is or reads at its own index, clean
   where it reads it there alone, or that no result reads. A loop reads no leaf
   at its own index; a scatter reads its target there, and a contraction its
   [init]. *)
let lending_pairs c =
  let read k = Array.exists (fun (_, r) -> lent_reads k r) c.results in
  let pair (wide, r) k =
    let l = c.leaves.(k) in
    if not (l.donated && l.operand.view = Plain && l.wide = wide) then None
    else if not (lent_reads k r) then if read k then None else Some (k, true)
    else
      match r with
      | Leaf _ -> Some (k, true)
      | Reads l -> (
          match List.assoc k l with
          | Own -> Some (k, true)
          | Own_flip | Own_max -> Some (k, false)
          | Flip | Max -> None)
      | Scatter (_, it, _) | Contract (_, it) -> Some (k, not it)
      | Loop _ -> None
  in
  let ks = List.init (Array.length c.leaves) Fun.id in
  Array.map (fun r -> List.filter_map (pair r) ks) c.results

(* Whether results in leaves' memory, as [took] says, each read the leaf the
   next one takes, around a cycle. *)
let cycles c took =
  let n = Array.length took in
  let next j i =
    i <> j
    && Option.is_some took.(j)
    &&
    match took.(i) with
    | Some k -> lent_reads k (snd c.results.(j))
    | None -> false
  in
  let rec reaches start j seen =
    List.exists
      (fun i ->
        next j i
        && (i = start
           || ((not (List.mem i seen)) && reaches start i (i :: seen))))
      (List.init n Fun.id)
  in
  List.exists (fun j -> reaches j j [ j ]) (List.init n Fun.id)

(* A call gives eager's values, its leaves donated or kept, whichever results
   take a leaf's memory. *)
let law_lending_values c =
  Compiled.here ();
  let eager, kept, donated =
    on_lending c
      {
        run =
          (fun dt of_int place flip ->
            let eager =
              lending_step dt of_int ~flip:Nx.flip c (lending_arguments dt c)
            in
            let g = lending_fn dt of_int ~flip c in
            let call ~donate = lending_call g dt place c ~donate in
            (List.map codes eager, call ~donate:false, call ~donate:true));
      }
  in
  let pairs = lending_pairs c in
  let took = Array.of_list (List.map snd donated) in
  let read k = Array.exists (fun (_, r) -> lent_reads k r) c.results in
  let some p = Array.exists Fun.id (Array.mapi p took) in
  let is p = Array.exists (fun (_, r) -> p r) c.results in
  cover "a leaf of one element" (c.n = 1);
  cover "a view leaf" (Array.exists (fun l -> l.operand.view <> Plain) c.leaves);
  cover "bfloat16" (c.dtype = Bf16);
  cover "int32" (c.dtype = I32);
  cover "two devices" c.cut;
  cover "a scatter" (is (function Scatter _ -> true | _ -> false));
  cover "a contraction" (is (function Contract _ -> true | _ -> false));
  cover "a loop" (is (function Loop _ -> true | _ -> false));
  cover "a result in a leaf's memory" (some (fun _ t -> Option.is_some t));
  cover "a staged pair"
    (some (fun j -> function
      | Some k -> List.assoc_opt k pairs.(j) = Some false
      | None -> false));
  cover "a cycle of stores" (cycles c took);
  cover "a leaf nothing reads taken"
    (some (fun _ -> function Some k -> not (read k) | None -> false));
  equal ~msg:"the leaves kept" (list codes_t) eager (List.map fst kept);
  equal ~msg:"the leaves donated" (list codes_t) eager (List.map fst donated)

(* The most pairs a choice of them holds, each leaf in one at most, and the most
   clean pairs among the choices that hold as many: every choice tried. *)
let greatest pairs =
  let rec go j taken =
    if j = Array.length pairs then (0, 0)
    else
      let take (k, clean) =
        if List.mem k taken then None
        else
          let n, c = go (j + 1) (k :: taken) in
          Some (n + 1, if clean then c + 1 else c)
      in
      List.fold_left max (go (j + 1) taken) (List.filter_map take pairs.(j))
  in
  go 0 []

(* [c] with its leaves in the other order, and its results. *)
let reversed c =
  let rev a = Array.of_list (List.rev (Array.to_list a)) in
  let leaf k = Array.length c.leaves - 1 - k in
  let result (wide, r) =
    match r with
    | Leaf k -> (wide, Leaf (leaf k))
    | Reads l -> (wide, Reads (List.map (fun (k, r) -> (leaf k, r)) l))
    | Scatter (k, it, add) -> (wide, Scatter (leaf k, it, add))
    | Contract (k, it) -> (wide, Contract (leaf k, it))
    | Loop k -> (wide, Loop (leaf k))
  in
  { c with leaves = rev c.leaves; results = rev (Array.map result c.results) }

(* As many results take a leaf's memory as the fitting pairs allow, and among
   such choices as many in clean pairs: the two counts of a reference that tries
   every choice, in either order of the leaves and of the results. On the host,
   where a result's memory names its leaf. *)
let law_lending_pairs c =
  Compiled.here ();
  let counts c =
    let pairs = lending_pairs c in
    let took =
      on_lending c
        {
          run =
            (fun dt of_int place flip ->
              List.map snd
                (lending_call
                   (lending_fn dt of_int ~flip c)
                   dt place c ~donate:true));
        }
    in
    let count (n, clean) j = function
      | None -> (n, clean)
      | Some k -> (
          match List.assoc_opt k pairs.(j) with
          | Some true -> (n + 1, clean + 1)
          | Some false -> (n + 1, clean)
          | None ->
              failf "result %d lies in leaf %d's memory, which does not fit" j k
          )
    in
    snd
      (List.fold_left
         (fun (j, acc) l -> (j + 1, count acc j l))
         (0, (0, 0))
         took)
  in
  let reference = greatest (lending_pairs c) in
  let fits =
    Array.fold_left (fun n l -> n + List.length l) 0 (lending_pairs c)
  in
  cover "a pair left out" (fst reference < fits);
  cover "a pair that is not clean" (snd reference < fst reference);
  cover "a result left without a leaf" (fst reference < Array.length c.results);
  let forward = counts c in
  equal ~msg:"pairs, and clean pairs" (pair int int) reference forward;
  equal ~msg:"the fields reversed" (pair int int) forward (counts (reversed c))

(* Steps whose greatest set of pairs a walk in field order misses, and steps
   that reach each kind of result, dtype and placement. *)
let lending_examples =
  let leaf ?(n = 4) ?(wide = false) ?(donated = true) ?(view = Plain)
      ?(dtype = F32) at =
    let s = [| (if wide then 2 * n else n) |] in
    { wide; donated; operand = lent_operand dtype view s at }
  in
  let step ?(n = 4) ?(dtype = F32) ?(cut = false) leaves results =
    {
      n;
      dtype;
      cut;
      leaves = Array.of_list leaves;
      results = Array.of_list results;
    }
  in
  let narrow l = (false, Reads l) in
  [
    (* A momentum step, the parameters first: they read the velocity at its own
       index alone and themselves through their gradient too, and the velocity
       reads the parameters through the gradient alone. *)
    step
      [ leaf 0; leaf 5 ]
      [ narrow [ (0, Own_max); (1, Own) ]; narrow [ (1, Own); (0, Max) ] ];
    (* A step at momentum 0: nothing reads the velocity, which the gradient
       takes. *)
    step [ leaf 0; leaf 5 ] [ narrow [ (0, Own_max) ]; narrow [ (0, Max) ] ];
    (* Two results that each read the other's leaf: a cycle of stores. *)
    step
      [ leaf 0; leaf 5 ]
      [ narrow [ (0, Own); (1, Own) ]; narrow [ (1, Own); (0, Own) ] ];
    (* A leaf nothing reads frees a leaf for a clean pair: the second result
       takes it, and the first the leaf it reads at its own index alone. *)
    step
      [ leaf 0; leaf 5; leaf 9 ]
      [ narrow [ (0, Own); (1, Own_flip) ]; narrow [ (0, Own_flip) ] ];
    (* More leaves that nothing reads than results: each result takes one. *)
    step [ leaf 0; leaf 5; leaf 9 ] [ narrow [ (0, Own_flip) ] ];
    (* A leaf returned twice, beside one nothing reads; a leaf kept, a view and
       one of another size lend nothing. *)
    step
      [
        leaf 0;
        leaf 5;
        leaf ~donated:false 9;
        leaf ~wide:true 2;
        leaf ~view:Strided 7;
      ]
      [
        (false, Leaf 0);
        (false, Leaf 0);
        narrow [ (2, Own) ];
        narrow [ (4, Own) ];
      ];
    (* Leaves of one element. *)
    step ~n:1
      [ leaf ~n:1 0; leaf ~n:1 5 ]
      [ narrow [ (0, Own); (1, Max) ]; narrow [ (1, Own) ] ];
    (* At bfloat16, a scatter whose updates read its target, which stages, a
       contraction of a kept argument into its [init], and a scatter added from
       a kept argument. *)
    (let leaf = leaf ~dtype:Bf16 in
     step ~dtype:Bf16
       [ leaf 0; leaf 5; leaf 9 ]
       [
         (false, Scatter (0, true, false));
         (false, Contract (1, false));
         (false, Scatter (2, false, true));
       ]);
    (* At int32, a loop that takes the leaf nothing reads, beside a result that
       stages, and a contraction of its [init] by itself. *)
    (let leaf = leaf ~dtype:I32 in
     step ~dtype:I32
       [ leaf 0; leaf 5; leaf ~wide:true 9 ]
       [ (false, Loop 0); narrow [ (0, Own_flip) ]; (true, Contract (2, true)) ]);
    (* Across two devices, a cycle of stores and a result that reads its leaf
       reversed, across the cut. *)
    step ~cut:true
      [ leaf 0; leaf 5; leaf 9 ]
      [
        narrow [ (0, Own); (1, Own) ];
        narrow [ (1, Own); (0, Own) ];
        narrow [ (2, Own_flip) ];
      ];
  ]

(* A decoder's step over two donated pools: each scatters a token's row at the
   slot its table names, and the scores read both pools' new values back through
   the table. Each pool is written in its own memory call after call, and the
   values keep eager's bits. *)
let test_pools () =
  Compiled.here ();
  let address x = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let slots = 5 and width = 3 in
  let table = Nx.create Nx.int64 [| 1; slots |] [| 4L; 0L; 3L; 1L; 2L |] in
  let row = Nx.reshape [| 1; width |] (fresh [| 0.5; -2.; 1.5 |]) in
  let step (keys, values) at =
    let target = Nx.take_along_axis ~axis:1 (Nx.reshape [| 1; 1 |] at) table in
    let into pool r = Nx.scatter ~axis:0 target r pool in
    let keys = into keys row and values = into values (Nx.neg row) in
    let seen pool = Nx.take ~axis:0 table pool in
    let scores = Nx.sum ~axes:[ 2 ] (Nx.mul (seen keys) (seen values)) in
    ((keys, values), scores)
  in
  let two = T.(pair tensor tensor) in
  let g = Rune.jit T.(two @-> tensor @-> returns (pair two tensor)) step in
  let pools () =
    (Nx.zeros f32 [| slots; width |], Nx.zeros f32 [| slots; width |])
  in
  let compiled = ref (pools ()) and eager = ref (pools ()) in
  for i = 0 to slots - 1 do
    let msg = Printf.sprintf "call %d" i in
    let at = Nx.create Nx.int64 [| 1 |] [| Int64.of_int i |] in
    let keys, values = !compiled in
    let before = (address keys, address values) in
    let calls = Rune.evaluations () in
    let pools, scores = g (Nx.donate keys, Nx.donate values) at in
    Compiled.here ();
    equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - calls);
    equal
      ~msg:(msg ^ ": each pool in its own memory")
      (Testable.pair memory_t memory_t)
      before
      (address (fst pools), address (snd pools));
    let e, e_scores = step !eager at in
    equal ~msg bits_t (bits e_scores) (bits scores);
    equal ~msg bits_t (bits (fst e)) (bits (fst pools));
    equal ~msg bits_t (bits (snd e)) (bits (snd pools));
    compiled := pools;
    eager := e
  done

(* A gather of 1000 reads from 99 positions: its gradient scatters 1000 updates
   into 99 positions, and compiles to eager's values, exact in any order since
   each sum is of small integers. *)
let test_dense_scatter () =
  Compiled.here ();
  let n = 99 and k = 1000 in
  let at j = Int64.of_int (j * 37 mod n) in
  let at = Nx.create Nx.int64 [| k |] (Array.init k at) in
  let w =
    Nx.create f64 [| k |] (Array.init k (fun j -> Float.of_int (j mod 7)))
  in
  let f x = Rune.grad' (fun x -> Nx.sum (Nx.mul (Nx.take ~axis:0 at x) w)) x in
  let x = Nx.create f64 [| n |] (Array.init n Float.of_int) in
  let expected = Value (Nx.to_array (f x)) in
  equal
    (outcome_t (array float_exact))
    expected
    (compiled (fun () -> Nx.to_array (Rune.jit' f x)))

(* A table read at positions of two axes, along its first axis or its second,
   every row several times through several of the positions' columns: the
   gradient is the gradient at the positions' flattening, the same sums in the
   same order, compiled too, and the program holds what the flattening's holds,
   a gradient of the table's size and no copy of the table per position. Lanes
   of positions under a map read the table alike. *)
let test_wide_take_grad axis =
  Compiled.here ();
  let rows = 16 and d = 8 and m = 6 and n = 20 in
  let lay s =
    if axis = 0 then Array.append s [| d |] else Array.append [| d |] s
  in
  let table = Nx.Rng.normal ~key:(Nx.Rng.key 1) f32 (lay [| rows |]) in
  let r = Nx.Rng.normal ~key:(Nx.Rng.key 3) f32 (lay [| m; n |]) in
  let at k = Int64.of_int (((k / n * 7) + (k mod n * 3)) mod rows) in
  let p = Nx.create Nx.int64 [| m; n |] (Array.init (m * n) at) in
  let wide w = Nx.sum (Nx.mul r (Nx.take ~axis p w)) in
  let flat w =
    Nx.sum
      (Nx.mul
         (Nx.reshape (lay [| m * n |]) r)
         (Nx.take ~axis (Nx.reshape [| m * n |] p) w))
  in
  let lanes w =
    let y = Rune.vmap' (fun p -> Nx.take ~axis p w) p in
    Nx.sum (Nx.mul r (if axis = 0 then y else Nx.moveaxis 0 1 y))
  in
  let expected = bits (Rune.grad' flat table) in
  let on_host (r, _) = Rig.equal r Rig.host in
  let bytes f =
    let s = T.(tensor @-> returns tensor) in
    snd (List.find on_host (Rune.footprint s (Rune.grad' f) table))
  in
  let held = bytes flat in
  List.iter
    (fun (msg, f) ->
      equal ~msg bits_t expected (bits (Rune.grad' f table));
      equal ~msg:(msg ^ ", compiled") (outcome_t bits_t) (Value expected)
        (compiled (fun () -> bits (Rune.jit' (Rune.grad' f) table)));
      equal
        ~msg:(msg ^ ", the bytes the first call allocates")
        int held (bytes f))
    [ ("positions of two axes", wide); ("lanes of positions", lanes) ]

(* Lanes of runs gathered from a table that carries no lane: the map reads the
   table as it is, so the gradient is the sum of the lanes' own, exact since
   each is a count, and the program holds less than two tables, where a copy a
   lane would hold forty. *)
let test_lanes_of_runs () =
  Compiled.here ();
  let rows = 512 and d = 16 and lanes = 40 and k = 4 in
  let table = Nx.Rng.normal ~key:(Nx.Rng.key 1) f32 [| rows; d |] in
  let at i = Int64.of_int (i * 7 mod (rows - k)) in
  let starts = Nx.create Nx.int64 [| lanes; k |] (Array.init (lanes * k) at) in
  (* Each run holds one row: the ends count 1 to [k]. *)
  let ends =
    Nx.create Nx.int64 [| lanes; k |]
      (Array.init (lanes * k) (fun i -> Int64.of_int ((i mod k) + 1)))
  in
  let gather starts ends w =
    Nx.Prim.eval ~by:"test" (Gather_ranges { size = k; starts; ends; x = w })
  in
  let runs = T.(pair tensor tensor @-> returns tensor) in
  let mapped w =
    Nx.sum (Rune.vmap runs (fun (s, e) -> gather s e w) (starts, ends))
  in
  let one_by_one w =
    let lane l = Nx.sum (gather (Nx.get [ l ] starts) (Nx.get [ l ] ends) w) in
    Nx.sum (Nx.stack (List.init lanes lane))
  in
  let expected = bits (Rune.grad' one_by_one table) in
  equal ~msg:"eager" bits_t expected (bits (Rune.grad' mapped table));
  equal ~msg:"compiled" (outcome_t bits_t) (Value expected)
    (compiled (fun () -> bits (Rune.jit' (Rune.grad' mapped) table)));
  let on_host (r, _) = Rig.equal r Rig.host in
  let s = T.(tensor @-> returns tensor) in
  less ~msg:"the bytes the first call allocates" int
    ~than:(2 * Nx.nbytes table)
    (snd (List.find on_host (Rune.footprint s (Rune.grad' mapped) table)))

(* Scatters into a donated target

   A scatter of 48 updates into 40 positions combines in its target's memory:
   the result takes it, and another result that reads the target reads it as
   it was. Of one scatter returned twice, one result takes the target's memory
   and the other is fresh. The other arguments keep their values. *)

let long_scatter () =
  let n = 40 and k = 48 in
  let at j = Int64.of_int (j * 7 mod (n + 1)) in
  let p = Nx.create Nx.int64 [| k |] (Array.init k at) in
  let u =
    Nx.create f32 [| k |] (Array.init k (fun j -> Float.of_int j /. 2.))
  in
  let x () = Nx.create f32 [| n |] (Array.init n (fun j -> -.Float.of_int j)) in
  (p, u, x)

let memory y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y))

let test_long_donated () =
  Compiled.here ();
  let p, u, x = long_scatter () in
  let f x = (Nx.scatter ~combine:Add ~axis:0 p u x, Nx.mul x x) in
  let s, sq = f (x ()) in
  let p0 = Nx.to_array p and u0 = bits u in
  let x = x () in
  let b = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let g = Rune.jit T.(tensor @-> returns (pair tensor tensor)) f in
  let before = Rune.evaluations () in
  let y, z = g (Nx.donate x) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal ~msg:"the scatter" bits_t (bits s) (bits y);
  equal ~msg:"the target read as it was" bits_t (bits sq) (bits z);
  equal ~msg:"the scatter in the target's memory" memory_t b (memory y);
  not_equal ~msg:"the square apart" memory_t b (memory z);
  equal ~msg:"the positions kept" (array int64) p0 (Nx.to_array p);
  equal ~msg:"the updates kept" bits_t u0 (bits u)

(* A cache donated flat, reshaped to rows for the scatter and back: the
   reshapes keep its elements in place, so the scatter combines there. *)
let test_long_flat () =
  let n = 40 and k = 48 and w = 3 in
  let at j = Int64.of_int (j * 7 mod (n + 1)) in
  let p = Nx.create Nx.int64 [| k; 1 |] (Array.init k at) in
  let half j = Float.of_int j /. 2. in
  let u = Nx.create f32 [| k; w |] (Array.init (k * w) half) in
  let f c =
    let rows = Nx.reshape [| n; w |] c in
    let s = Nx.scatter ~combine:Add ~axis:0 p u rows in
    Nx.reshape [| n * w |] s
  in
  let x () =
    Nx.create f32 [| n * w |] (Array.init (n * w) (fun j -> -.Float.of_int j))
  in
  let expected = bits (f (x ())) in
  let before = Rune.evaluations () in
  let took, y = in_place (Rune.jit' f) (x ()) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal bits_t expected (bits y);
  takes ~msg:"in the cache's memory" true took

let test_long_twice () =
  Compiled.here ();
  let p, u, x = long_scatter () in
  let f x =
    let s = Nx.scatter ~combine:Add ~axis:0 p u x in
    (s, s)
  in
  let s, _ = f (x ()) in
  let x = x () in
  let b = Nx.Repr.read ~by:"test" x Nx_array.buffer in
  let g = Rune.jit T.(tensor @-> returns (pair tensor tensor)) f in
  let before = Rune.evaluations () in
  let y, z = g (Nx.donate x) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal ~msg:"the first" bits_t (bits s) (bits y);
  equal ~msg:"the second" bits_t (bits s) (bits z);
  equal ~msg:"one in the target's memory" int 1
    (List.length
       (List.filter (fun r -> Rig.Buffer.overlaps b (memory r)) [ y; z ]));
  not_equal ~msg:"apart" memory_t (memory y) (memory z)

(* A scatter into a fresh target combines in the storage of its result: the
   first call holds the result alone. *)
let test_scatter_held () =
  let n = 4096 and k = 8 in
  let at j = Int64.of_int (j * 509) in
  let p = Nx.create Nx.int64 [| k |] (Array.init k at) in
  let u = Nx.create f32 [| k |] (Array.init k Float.of_int) in
  let s = T.(pair tensor tensor @-> returns tensor) in
  let f (p, u) = Nx.scatter ~axis:0 p u (Nx.zeros f32 [| n |]) in
  let on_host (r, _) = Rig.equal r Rig.host in
  Compiled.here ();
  equal ~msg:"the bytes the first call allocates" int
    (Rig.allocation Rig.host (4 * n))
    (snd (List.find on_host (Rune.footprint s f (p, u))))

(* A scatter reads its target at its own index, so its donated target lends to
   it. *)
let test_scatter_lends () =
  let p = Nx.create Nx.int64 [| 2 |] [| 2L; 0L |] in
  let u = Nx.create f32 [| 2 |] [| 9.; -0. |] in
  let f x = Nx.scatter ~axis:0 p u x in
  let m () = Nx.create f32 [| 3 |] [| 1.; 2.; 3. |] in
  let expected = bits (f (m ())) in
  let took, y = in_place (Rune.jit' f) (m ()) in
  equal bits_t expected (bits y);
  takes ~msg:"in place" true took

(* Widened results

   A remat's backward pass and a scan's step are calls compiled on their own. A
   result of one that casts a narrower value to a dtype holding each of its
   values in more bits, moved, reshaped or assembled over a fill the narrower
   dtype holds exactly, is stored narrow and cast where it is read; one the
   program returns or passes on, directly or through a copy or a reshape, keeps
   its type. Either way the call gives eager's bits. *)

type widening = Widening : ('v, 'a) Nx.dtype * ('w, 'b) Nx.dtype -> widening

let float_widenings =
  [
    Widening (Nx.bfloat16, f32);
    Widening (Nx.float16, f32);
    Widening (Nx.bfloat16, f64);
    Widening (f32, f64);
  ]

let widenings =
  float_widenings
  @ [
      Widening (Nx.int8, Nx.int32);
      Widening (Nx.uint8, f32);
      Widening (Nx.int16, Nx.int64);
      Widening (Nx.float8_e4m3fn, f32);
      Widening (Nx.float8_e5m2, Nx.float16);
      Widening (Nx.complex64, Nx.complex128);
    ]

(* How the result places the cast's elements: [Inner] casts a placed value,
   [Outer] places a cast one. [Padded] pads with the case's fill. [Pieces] keeps
   the first row and the rows from the third on, under a row of the fill: an
   assembly of several pieces, whose gradient is an assembly of two pieces over
   zeros. [Thirds] concatenates three runs of rows, each cast on its own at
   either position: the gradient of a fused weight's three parts.
   [Column_pieces] and [Column_thirds] are [Pieces] and [Thirds] along the
   columns, [Interleaved] the even columns then the odd ones, [Evens_and_one]
   the even columns then the second, and [Overlapping] two runs of columns that
   share one, each part cast on its own: on a weight cut along its rows, each
   part's gradient is pieces of the weight's, and two parts that share a column
   add there. [Transposed_parts], [Flattened_parts] and [Broadcast_parts] are
   two parts of the weight's transpose, of its flattening and of a broadcast of
   it, whose gradients' pieces move back through that movement. *)
type move =
  | Same
  | Transposed
  | Flipped
  | Sliced
  | Strided
  | Reshaped
  | Padded
  | Broadcast
  | Twice
  | Pieces
  | Thirds
  | Column_pieces
  | Column_thirds
  | Interleaved
  | Evens_and_one
  | Overlapping
  | Transposed_parts
  | Flattened_parts
  | Broadcast_parts

let all_moves =
  [|
    Same;
    Transposed;
    Flipped;
    Sliced;
    Strided;
    Reshaped;
    Padded;
    Broadcast;
    Twice;
    Pieces;
    Thirds;
    Transposed_parts;
    Flattened_parts;
    Broadcast_parts;
  |]

type position = Inner | Outer

(* What the program does with the result: [Read] adds it to itself, [Passed]
   gives it to a remat, [Scanned] to a scan as its rows. *)
type reader = Read | Returned | Copied | Flattened | Passed | Scanned
type construct = Remat | Scan

type widened = {
  widening : widening;
  construct : construct;
  move : move;
  position : position;
  reader : reader;
  rows : int;  (** A scan's steps. *)
  shape : int * int;  (** A row's, or a remat's weight's. *)
  fill : float;
  values : float array;
  across : bool;  (** Whether a remat's operands are cut across two devices. *)
}

let rows a b x =
  let r = (Nx.shape x).(0) in
  Nx.slice [ Nx.R (Int.min a r, Int.min b r) ] x

let thirds x =
  let r = (Nx.shape x).(0) in
  let k = r / 3 in
  [ rows 0 k x; rows k (2 * k) x; rows (2 * k) r x ]

let cols a b x =
  let c = (Nx.shape x).(1) in
  Nx.slice [ Nx.A; Nx.R (Int.min a c, Int.min b c) ] x

(* The parts [m] casts each of on its own, and the axis it joins them along. *)
let parts m x =
  let c = (Nx.shape x).(1) in
  let k = c / 3 in
  match m with
  | Thirds -> Some (0, thirds x)
  | Column_thirds -> Some (1, [ cols 0 k x; cols k (2 * k) x; cols (2 * k) c x ])
  | Interleaved ->
      let from i = Nx.slice [ Nx.A; Nx.Rs (i, c, 2) ] x in
      Some (1, [ from 0; from 1 ])
  | Evens_and_one ->
      Some (1, [ Nx.slice [ Nx.A; Nx.Rs (0, c, 2) ] x; cols 1 2 x ])
  | Overlapping -> Some (1, [ cols 0 (k + 1) x; cols k c x ])
  | Transposed_parts ->
      let t = Nx.transpose x in
      Some (0, [ rows 0 (c / 2) t; rows (c / 2) c t ])
  | Flattened_parts ->
      let r = (Nx.shape x).(0) in
      let f = Nx.reshape [| r * c |] x in
      Some (0, [ rows 0 c f; rows c (r * c) f ])
  | Broadcast_parts ->
      let r = (Nx.shape x).(0) in
      let b = Nx.broadcast_to [| 2; r; c |] x in
      let half i lo hi = Nx.slice [ Nx.R (i, i + 1); Nx.R (lo, hi) ] b in
      Some (1, [ half 0 0 (r / 2); half 1 (r / 2) r ])
  | _ -> None

let moved : type v s d. fill:float -> move -> (v, s, d) Nx.t -> (v, s, d) Nx.t =
 fun ~fill m x ->
  let r = (Nx.shape x).(0) and c = (Nx.shape x).(1) in
  let fill = Nx.Dtype.of_float (Nx.dtype x) fill in
  match m with
  | Same -> x
  | Transposed -> Nx.transpose x
  | Flipped -> Nx.flip x
  | Sliced -> rows 0 2 x
  | Strided -> Nx.slice [ Nx.A; Nx.Rs (0, c, 2) ] x
  | Reshaped -> Nx.reshape [| c; r |] x
  | Padded -> Nx.pad [| (1, 0); (0, 2) |] fill x
  | Broadcast -> Nx.broadcast_to [| 2; r; c |] x
  | Twice -> Nx.flip ~axes:[ 0 ] (Nx.transpose x)
  | Pieces ->
      Nx.concatenate ~axis:0
        [ rows 0 1 x; Nx.pad [| (1, 0); (0, 0) |] fill (rows 2 r x) ]
  | Column_pieces ->
      Nx.concatenate ~axis:1
        [ cols 0 1 x; Nx.pad [| (0, 0); (1, 0) |] fill (cols 2 c x) ]
  | Thirds | Column_thirds | Interleaved | Evens_and_one | Overlapping
  | Transposed_parts | Flattened_parts | Broadcast_parts ->
      let axis, xs = Option.get (parts m x) in
      Nx.concatenate ~axis xs

let cast_moved ~fill m position dt x =
  match (parts m x, position) with
  | Some (axis, xs), _ -> Nx.concatenate ~axis (List.map (Nx.cast dt) xs)
  | None, Inner -> Nx.cast dt (moved ~fill m x)
  | None, Outer -> moved ~fill m (Nx.cast dt x)

let read : type v s d. reader -> (v, s, d) Nx.t -> (v, s, d) Nx.t =
 fun r y ->
  match r with
  | Read -> Nx.add y y
  | Returned -> y
  | Copied -> Nx.copy y
  | Flattened -> Nx.reshape [| -1 |] y
  | Passed -> Rune.remat T.(tensor @-> returns tensor) Nx.neg y
  | Scanned ->
      snd
        (Rune.scan T.unit T.tensor T.tensor
           (fun () r -> ((), Nx.neg r))
           ~init:() y)

(* An array of [dt] at shape [s] from [values], integers for an integer
   dtype. *)
let filled (type v a) (dt : (v, a) Nx.dtype) s values =
  let n = Array.fold_left ( * ) 1 s in
  let at i =
    let v = values.(i mod Array.length values) in
    match Nx.Dtype.kind dt with
    | Float | Complex -> v
    | _ -> if Float.is_finite v then Float.round (Float.rem v 100.) else 7.
  in
  Nx.cast dt (Nx.create f64 s (Array.init n at))

let move_name = function
  | Same -> "same"
  | Transposed -> "transposed"
  | Flipped -> "flipped"
  | Sliced -> "sliced"
  | Strided -> "strided"
  | Reshaped -> "reshaped"
  | Padded -> "padded"
  | Broadcast -> "broadcast"
  | Twice -> "transposed and flipped"
  | Pieces -> "in two pieces"
  | Thirds -> "in three parts"
  | Column_pieces -> "in two pieces of columns"
  | Column_thirds -> "in three parts of columns"
  | Interleaved -> "in even and odd columns"
  | Evens_and_one -> "in even columns and the second"
  | Overlapping -> "in two parts of columns that share one"
  | Transposed_parts -> "in two parts of its transpose"
  | Flattened_parts -> "in two parts of its flattening"
  | Broadcast_parts -> "in two parts of a broadcast"

let pp_widened ppf w =
  let reader = function
    | Read -> "read"
    | Returned -> "returned"
    | Copied -> "copied"
    | Flattened -> "flattened"
    | Passed -> "passed"
    | Scanned -> "scanned"
  in
  let (Widening (nd, wd)) = w.widening in
  Format.fprintf ppf "%s, %a to %a, %s %s over %h, %s, %d rows of %dx%d%s"
    (match w.construct with Remat -> "remat" | Scan -> "scan")
    Nx.pp_dtype nd Nx.pp_dtype wd (move_name w.move)
    (match w.position with Inner -> "inside" | Outer -> "outside")
    w.fill (reader w.reader) w.rows (fst w.shape) (snd w.shape)
    (if w.across then ", cut" else "")

let widened_values =
  let open Gen in
  let special =
    of_list
      [ 0.; -0.; 1.; -1.5; 3.25; 1e30; -1e-30; infinity; neg_infinity; nan ]
  in
  array ~size:(constant 12)
    (frequency [ (1, special); (2, float_range (-300.) 300.) ])

(* Fills: [1.5] and [0.] that every dtype here holds, [0.1] that rounds at each
   narrower float, [300.] beyond an 8-bit integer's range, [-0.] that no integer
   holds, [infinity] that float8_e4m3fn saturates, [65504.] float16's largest,
   and a NaN. *)
let fills = [ 1.5; 0.; 0.1; 300.; -0.; infinity; 65504.; nan ]

(* The moves of a value cut along axis 0 that keep it cut: a strided slice along
   axis 1, and parts along axis 1, apart or sharing a column. *)
let cut_moves =
  [
    Same;
    Transposed;
    Strided;
    Column_pieces;
    Column_thirds;
    Interleaved;
    Evens_and_one;
    Overlapping;
    Transposed_parts;
  ]

let widened_cases =
  let open Gen in
  (let* construct = of_list [ Remat; Scan ] in
   let* widening =
     of_list (if construct = Remat then float_widenings else widenings)
   in
   let* across = if construct = Remat then bool else constant false in
   let+ move = of_list (if across then cut_moves else Array.to_list all_moves)
   and+ position = of_list [ Inner; Outer ]
   and+ reader =
     (* A scan over a value cut across two devices is evaluated. *)
     of_list
       ([ Read; Returned; Copied; Flattened; Passed ]
       @ if across then [] else [ Scanned ])
   and+ rows = of_list [ 0; 1; 3 ]
   and+ shape = of_list [ (4, 6); (1, 6); (3, 1); (0, 6) ]
   and+ fill = of_list fills
   and+ values = widened_values in
   {
     widening;
     construct;
     move;
     position;
     reader;
     rows;
     shape;
     fill;
     values;
     across;
   })
  |> with_pp pp_widened

(* Every move with each construct, the result read: a remat's gradient of a cast
   of the placed weight and a scan's placed cast, so every run compiles each
   placement stored narrow. Then each other reader, with each construct. Then a
   scan's rows in several pieces over each fill, at the widenings that hold it
   or not, so every run compiles an assembly the fill keeps wide. Then a remat's
   gradient of a cast of a strided slice of a weight cut across two devices, at
   each widening, and of its parts along the columns, apart or sharing one, or
   of its transpose, over values that hold zeros of both signs. *)
let widened_examples =
  let values = [| 1.5; -0.; nan; 3.; -2.25; infinity |] in
  let example ?(fill = 1.5) i construct move reader =
    {
      widening =
        (if construct = Remat then List.nth float_widenings (i mod 4)
         else List.nth widenings (i mod List.length widenings));
      construct;
      move;
      position = (if construct = Remat then Inner else Outer);
      reader;
      rows = 3;
      shape = (4, 6);
      fill;
      values;
      across = false;
    }
  in
  let read i =
    example i (if i mod 2 = 0 then Remat else Scan) all_moves.(i / 2) Read
  in
  let passed i =
    example i
      (if i mod 2 = 0 then Remat else Scan)
      Transposed
      [| Returned; Copied; Flattened; Passed; Scanned |].(i / 2)
  in
  let pieces widening fills =
    List.map
      (fun fill -> { (example ~fill 1 Scan Pieces Read) with widening })
      fills
  in
  List.init (2 * Array.length all_moves) read
  @ List.init 10 passed
  @ pieces (Widening (Nx.bfloat16, f32)) fills
  @ pieces (Widening (Nx.int8, Nx.int32)) [ 300.; -0.; 0.1 ]
  @ pieces (Widening (Nx.float8_e4m3fn, f32)) [ infinity; -0.; 1.5 ]
  @ pieces (Widening (Nx.float8_e5m2, Nx.float16)) [ 65504.; nan ]
  @ pieces (Widening (Nx.complex64, Nx.complex128)) [ 1.5; 0.1 ]
  @ List.map
      (fun widening ->
        { (example 0 Remat Strided Read) with widening; across = true })
      float_widenings
  @ List.mapi
      (fun i (move, values) ->
        { (example i Remat move Read) with across = true; values })
      [
        (Column_pieces, [| 1.5; -0.; 0.; nan; -2.25; infinity |]);
        (Column_thirds, [| 1.5; -0.; 0.; nan; -2.25; infinity |]);
        (Interleaved, [| 1.5; -0.; 0.; nan; -2.25; infinity |]);
        (* The shared column adds finite values of distinct sums. *)
        (Overlapping, [| 1.5; -0.; 3.; -2.25; 0.; 5. |]);
        (Transposed_parts, [| 1.5; -0.; 0.; nan; -2.25; infinity |]);
      ]

(* Whether the result [w] reads is an assembly of widened pieces over a fill: a
   gradient of a cast of a slice of the weight or of its parts apart, or a
   scan's output that pads its cast row or assembles its cast parts. *)
let assembled w =
  w.reader = Read
  &&
  match (w.construct, w.position, w.move) with
  | Remat, _, (Thirds | Column_thirds | Interleaved | Evens_and_one)
  | Remat, _, (Transposed_parts | Flattened_parts | Broadcast_parts)
  | Remat, Inner, (Sliced | Strided | Pieces | Column_pieces) ->
      true
  | Scan, _, Thirds | Scan, Outer, (Padded | Pieces) -> true
  | _ -> false

(* A check on the host or on two devices. *)
type widened_check =
  | On_host of Nx.host Batch.check
  | On_two of Two.d Batch.check

let widened_check w =
  let (Widening (nd, wd)) = w.widening in
  let r, c = w.shape in
  let kind : type v s. (v, s) Nx.dtype -> string =
   fun dt ->
    match Nx.Dtype.kind dt with
    | Float -> if Nx.Dtype.bits dt = 8 then "float8" else "float"
    | Complex -> "complex"
    | Signed | Unsigned | Boolean -> "integer"
  in
  cover "a remat" (w.construct = Remat);
  cover "a cut slice" (w.across && w.move = Strided && w.reader = Read);
  cover "parts of a cut weight"
    (w.across && w.reader = Read
    && List.mem w.move
         [ Column_pieces; Column_thirds; Interleaved; Evens_and_one ]);
  cover "parts of a cut weight that share a column"
    (w.across && w.reader = Read && w.move = Overlapping);
  cover "parts moved back through a movement"
    (w.reader = Read
    && List.mem w.move [ Transposed_parts; Flattened_parts; Broadcast_parts ]);
  cover "parts of a cut weight moved back through a transpose"
    (w.across && w.reader = Read && w.move = Transposed_parts);
  cover "a scan" (w.construct = Scan);
  cover "an integer widening" (kind nd = "integer");
  cover "a float8 widening" (kind nd = "float8");
  cover "a complex widening" (kind nd = "complex");
  cover "a zero-size result" (r = 0 || w.rows = 0);
  cover "a moved cast" (w.move <> Same && w.position = Outer);
  cover "a cast of a moved value" (w.move <> Same && w.position = Inner);
  cover "an assembly of widened pieces read" (assembled w);
  cover "a result read" (w.reader = Read);
  cover "a result passed on" (w.reader <> Read);
  let pieces = assembled w && w.construct = Scan && w.move = Pieces in
  cover "widened pieces over a NaN" (pieces && Float.is_nan w.fill);
  cover "widened pieces over -0."
    (pieces && w.fill = 0. && Float.sign_bit w.fill);
  cover "widened pieces over a fill that rounds"
    (pieces && w.fill = 0.1 && kind nd <> "integer");
  cover "widened pieces over an integer fill out of range"
    (pieces && w.fill = 300. && kind nd = "integer");
  let check s x f =
    let eager = outcome (fun () -> codes (f x)) in
    checking codes_t eager s x codes f
  in
  let fill = w.fill in
  match w.construct with
  | Remat ->
      let body (wt, h) = Nx.mul (cast_moved ~fill w.move w.position nd wt) h in
      let f (wt, h) =
        let s = T.(pair tensor tensor @-> returns tensor) in
        read w.reader
          (Rune.grad' (fun wt -> Nx.sum (Rune.remat s body (wt, h))) wt)
      in
      (* [h] lies where the moved weight does. *)
      let args wt =
        let moved = cast_moved ~fill w.move w.position nd wt in
        let h = filled nd (Nx.shape moved) (Array.map Float.neg w.values) in
        (wt, Nx.place (Nx.placement moved) h)
      in
      let wt = filled wd [| r; c |] w.values in
      if not w.across then On_host (check T.(pair tensor tensor) (args wt) f)
      else
        (* Cut across two devices, the result is the one on the host where nx
           routes it: a flattening of a cut value raises. *)
        let x = args (Nx.place (on Cut) wt) in
        let eager = outcome (fun () -> codes (f x)) in
        (match eager with
        | Value _ ->
            equal ~msg:"eager, cut, against the host" (outcome_t codes_t)
              (outcome (fun () -> codes (f (args wt))))
              eager
        | Raised _ -> ());
        On_two (checking codes_t eager T.(pair tensor tensor) x codes f)
  | Scan ->
      let xs = filled nd [| w.rows; r; c |] w.values in
      let f xs =
        let step carry x = (carry, cast_moved ~fill w.move w.position wd x) in
        let init = Nx.scalar f32 0. in
        read w.reader (snd (Rune.scan T.tensor T.tensor T.tensor step ~init xs))
      in
      On_host (check T.tensor xs f)

(* A case draws eight programs, which compile to one on each set of devices. *)
let law_widened ws =
  Compiled.here ();
  let cs = List.map widened_check ws in
  Batch.checks (List.filter_map (function On_host c -> Some c | _ -> None) cs);
  Batch.checks (List.filter_map (function On_two c -> Some c | _ -> None) cs)

(* The bytes a first call of [f] over [x] allocates on the host. *)
let host_bytes s f x =
  snd (List.find (fun (r, _) -> Rig.equal r Rig.host) (Rune.footprint s f x))

let pp_move_at ppf (m, position) =
  Format.fprintf ppf "%s, cast %s" (move_name m)
    (match position with Inner -> "after" | Outer -> "before")

let scan step xs =
  snd (Rune.scan T.tensor T.tensor T.tensor step ~init:(Nx.scalar f32 0.) xs)

let bf_rows n =
  Nx.cast Nx.bfloat16 (Nx.Rng.normal ~key:(Nx.Rng.key 1) f32 [| n; 64; 32 |])

(* A scan's output that widens a bfloat16 row, moved, reshaped, or assembled
   over a fill bfloat16 holds, takes the bytes of the narrow output cast after
   the scan: it is stored narrow. So it is where the program reads it, passes it
   to a remat, scans it as rows, captures it in a switch or passes it to a remat
   it differentiates, whose loops read the narrow storage and widen it where
   they read it. Captured by a scan's or an iterate's step, which widens it
   where it reads it, it saves what an operation's read saves against the same
   program over float32 rows, and a widened argument so captured costs what the
   float32 argument costs. Returned, copied or flattened, it takes the bytes of
   the same output over float32 rows: it keeps its type. *)
let test_widened_scan () =
  Compiled.here ();
  let xs = bf_rows 8 in
  let wide = Nx.cast f32 xs in
  let bytes f x = host_bytes T.(tensor @-> returns tensor) f x in
  let widened m position xs =
    scan (fun c x -> (c, cast_moved ~fill:1.5 m position f32 x)) xs
  in
  let plain m xs = scan (fun c x -> (c, moved ~fill:1.5 m x)) xs in
  let read_narrow =
    [
      (Same, Inner);
      (Transposed, Inner);
      (Twice, Inner);
      (Strided, Inner);
      (Flipped, Outer);
      (Sliced, Outer);
      (Reshaped, Outer);
      (Padded, Outer);
      (Broadcast, Outer);
      (Pieces, Outer);
      (Thirds, Outer);
    ]
  in
  let name (m, position) = Format.asprintf "%a" pp_move_at (m, position) in
  equal ~msg:"read"
    (list (pair string int))
    (List.map
       (fun (m, p) ->
         (name (m, p), bytes (fun xs -> read Read (Nx.cast f32 (plain m xs))) xs))
       read_narrow)
    (List.map
       (fun (m, p) ->
         (name (m, p), bytes (fun xs -> read Read (widened m p xs)) xs))
       read_narrow);
  let switched y =
    let i = Nx.cast Nx.int32 (Nx.greater_s (Nx.sum y) 1e30) in
    Rune.switch T.tensor i [ (fun () -> Nx.neg y); (fun () -> Nx.exp y) ]
  in
  let rematted y =
    let s = T.(pair tensor tensor @-> returns tensor) in
    Rune.grad'
      (fun v ->
        Nx.sum (Rune.remat s (fun (a, b) -> Nx.mul (Nx.sin a) b) (v, y)))
      y
  in
  let passed =
    [
      ("a remat", read Passed);
      ("a scan's rows", read Scanned);
      ("a switch's capture", switched);
      ("a differentiated remat", rematted);
    ]
  in
  equal ~msg:"passed"
    (list (pair string int))
    (List.map
       (fun (s, r) ->
         (s, bytes (fun xs -> r (Nx.cast f32 (plain Transposed xs))) xs))
       passed)
    (List.map
       (fun (s, r) -> (s, bytes (fun xs -> r (widened Transposed Inner xs)) xs))
       passed);
  let scanned y =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c r -> (Nx.add (Nx.mul c r) y, ()))
         ~init:(Nx.zeros_like y)
         (Nx.create f32 [| 3 |] [| 1.; 2.; 3. |]))
  in
  let iterated y =
    snd
      (Rune.iterate
         T.(pair tensor tensor)
         ~max:3
         ~until:(fun (i, _) -> Nx.greater_equal_s i 2.)
         (fun (i, c) -> (Nx.add_s i 1., Nx.add (Nx.mul_s c 1.5) y))
         (Nx.scalar f32 0., Nx.zeros_like y))
  in
  let captured =
    [ ("a scan's capture", scanned); ("an iterate's capture", iterated) ]
  in
  let saved =
    bytes (fun xs -> read Read (plain Transposed xs)) wide
    - bytes (fun xs -> read Read (widened Transposed Inner xs)) xs
  in
  equal ~msg:"captured"
    (list (pair string int))
    (List.concat_map
       (fun (s, r) ->
         [
           (s, bytes (fun xs -> r (plain Transposed xs)) wide - saved);
           (s ^ ", an argument", bytes r wide);
         ])
       captured)
    (List.concat_map
       (fun (s, r) ->
         [
           (s, bytes (fun xs -> r (widened Transposed Inner xs)) xs);
           (s ^ ", an argument", bytes (fun xs -> r (Nx.cast f32 xs)) xs);
         ])
       captured);
  let kept =
    [ ("returned", Returned); ("copied", Copied); ("flattened", Flattened) ]
  in
  let plain_bytes (s, r) =
    (s, bytes (fun xs -> read r (plain Transposed xs)) wide)
  in
  let widened_bytes (s, r) =
    (s, bytes (fun xs -> read r (widened Transposed Inner xs)) xs)
  in
  equal ~msg:"kept"
    (list (pair string int))
    (List.map plain_bytes kept)
    (List.map widened_bytes kept)

(* A value the program stores for several readers, a bfloat16 map of a draw read
   by a sum and by a scan, is read by the scan's step where the program holds
   it, moved or not, and so is a cast of it to float32, the cast before or after
   the movement: each takes the bytes of the stored rows cast in the step. A
   float32 value so stored is read in place transposed as unmoved. Each scan
   gives eager's bits; the sum, over [float32], may sum in another order. *)
let test_stored_rows () =
  Compiled.here ();
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 2) f32 [| 64; 64 |] in
  let k = Nx.Rng.key 5 in
  let stored dt (k, x) =
    Nx.cast dt (Nx.mul (Nx.Rng.normal ~key:k f32 [| 64; 64 |]) x)
  in
  let rows xs =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c r -> (Nx.add (Nx.mul_s c 0.5) (Nx.cast f32 r), ()))
         ~init:(Nx.zeros f32 [| 64 |]) xs)
  in
  let s = T.(pair Nx.Rng.ptree tensor @-> returns (pair tensor tensor)) in
  let check dt name scan =
    let f kx =
      let d = stored dt kx in
      (Nx.sum (Nx.cast f32 d), scan d)
    in
    let _, ez = f (k, x) and _, z = Rune.jit s f (k, x) in
    equal ~msg:(name ^ ": the scan") bits_t (bits ez) (bits z);
    (name, host_bytes s f (k, x))
  in
  let narrow =
    [
      ("rows", rows);
      ("rows cast", fun d -> rows (Nx.cast f32 d));
      ("transposed", fun d -> rows (Nx.transpose d));
      ("transposed, then cast", fun d -> rows (Nx.cast f32 (Nx.transpose d)));
      ("cast, then transposed", fun d -> rows (Nx.transpose (Nx.cast f32 d)));
    ]
  in
  let bf = Nx.bfloat16 in
  equal ~msg:"bfloat16"
    (list (pair string int))
    (List.map (fun (name, _) -> check bf name rows) narrow)
    (List.map (fun (name, scan) -> check bf name scan) narrow);
  equal ~msg:"float32"
    (list (pair string int))
    [ check f32 "rows" rows ]
    [ check f32 "rows" (fun d -> rows (Nx.transpose d)) ]

(* A loop reads a widening of a narrower value narrow and widens it in its step,
   wherever the narrower value lies: computed for the scan alone, made in an
   enclosing scan's step, or an argument of any dtype that the wider one holds
   exactly. Each takes the bytes of the step casting the narrow value itself,
   and gives its bits. *)
let test_widened_inputs () =
  Compiled.here ();
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 2) f32 [| 64; 64 |] in
  let rows wd xs =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c r -> (Nx.add (Nx.mul_s c 0.5) (Nx.cast wd r), ()))
         ~init:(Nx.zeros wd [| Nx.dim 1 xs |])
         xs)
  in
  let both name f g x =
    let s = T.(tensor @-> returns tensor) in
    let z = Rune.jit s f x and ez = g x in
    equal ~msg:(name ^ ": the scan") bits_t (bits ez) (bits z);
    ((name, host_bytes s g x), (name, host_bytes s f x))
  in
  let bf = Nx.bfloat16 in
  let computed x = Nx.cast bf (Nx.sin (Nx.mul_s x 4.)) in
  let enclosing inner x =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c r ->
           let d = Nx.cast bf (Nx.mul_s (Nx.sin r) 3.) in
           let read = Nx.max ~axes:[ 1 ] (Nx.cast f32 d) in
           (Nx.add (Nx.add c read) (Nx.slice [ Nx.R (0, 16) ] (inner d)), ()))
         ~init:(Nx.zeros f32 [| 16 |])
         (Nx.reshape [| 4; 16; 64 |] x))
  in
  let branch x taken =
    let i = Nx.cast Nx.int32 (Nx.less_s (Nx.sum x) 1e30) in
    Rune.switch T.tensor i [ (fun () -> Nx.neg x); taken ]
  in
  let remat (type b) x (m : (b, _, _) Nx.t) (widen : (b, _, _) Nx.t -> _) =
    let s = T.(pair tensor tensor @-> returns tensor) in
    Rune.grad T.tensor
      (fun v ->
        Nx.sum (Rune.remat s (fun (a, b) -> Nx.mul (Nx.sin a) (widen b)) (v, m)))
      x
  in
  let argument nd wd =
    let name = Format.asprintf "%a to %a" Nx.pp_dtype nd Nx.pp_dtype wd in
    both name
      (fun x -> rows wd (Nx.cast wd (Nx.cast nd x)))
      (fun x -> rows wd (Nx.cast nd x))
      x
  in
  let in_step, outside =
    List.split
      [
        both "computed, read by the scan alone"
          (fun x -> rows f32 (Nx.cast f32 (computed x)))
          (fun x -> rows f32 (computed x))
          x;
        both "computed, read transposed by the scan alone"
          (fun x -> rows f32 (Nx.cast f32 (Nx.transpose (computed x))))
          (fun x -> rows f32 (Nx.transpose (computed x)))
          x;
        both "made in an enclosing scan's step"
          (enclosing (fun d -> rows f32 (Nx.transpose (Nx.cast f32 d))))
          (enclosing (fun d -> rows f32 (Nx.transpose d)))
          x;
        argument Nx.float8_e4m3fn Nx.float16;
        argument bf f64;
        both "a switch's computed capture"
          (fun x ->
            let a = Nx.cast f32 (computed x) in
            branch x (fun () -> Nx.exp a))
          (fun x ->
            let a = computed x in
            branch x (fun () -> Nx.exp (Nx.cast f32 a)))
          x;
        both "a switch's computed capture, read after it too"
          (fun x ->
            let a = Nx.cast f32 (computed x) in
            Nx.add a (branch x (fun () -> Nx.exp a)))
          (fun x ->
            let a = computed x in
            Nx.add (Nx.cast f32 a) (branch x (fun () -> Nx.exp (Nx.cast f32 a))))
          x;
        both "a switch's computed float8 capture"
          (fun x ->
            let a = Nx.cast Nx.float16 (Nx.cast Nx.float8_e4m3fn x) in
            branch x (fun () -> Nx.cast f32 (Nx.exp a)))
          (fun x ->
            let a = Nx.cast Nx.float8_e4m3fn x in
            branch x (fun () -> Nx.cast f32 (Nx.exp (Nx.cast Nx.float16 a))))
          x;
        both "a differentiated remat's computed argument"
          (fun x -> remat x (Nx.cast f32 (computed x)) Fun.id)
          (fun x -> remat x (computed x) (Nx.cast f32))
          x;
      ]
  in
  equal (list (pair string int)) in_step outside

(* A step reads a capture that widens a narrower value at the narrower type, of
   any dtype the wider one holds exactly, a [bool] or a byte float's included:
   an argument takes no storage of its own, as a wide argument the step reads
   uncast, and a value the program computes takes its narrow bytes. Each gives
   eager's bits. *)
let test_widened_captures () =
  Compiled.here ();
  let x =
    Nx.create f32 [| 64; 64 |]
      (Array.init 4096 (fun i -> (Float.of_int (i * 37 mod 101) -. 50.) /. 8.))
  in
  let s = T.(pair tensor tensor @-> returns tensor) in
  let captured wd w r =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c row ->
           let w = Nx.cast wd w in
           let c = Nx.cast wd (Nx.reshape [| 1; 64 |] c) in
           ( Nx.add row
               (Nx.mul_s (Nx.cast f32 (Nx.max ~axes:[ 1 ] (Nx.mul w c))) 1e-3),
             () ))
         ~init:(Nx.zeros f32 [| 64 |]) r)
  in
  let checked name f a =
    let z = Rune.jit s f a and ez = f a in
    equal ~msg:name bits_t (bits ez) (bits z);
    (name, host_bytes s f a)
  in
  let reference = host_bytes s (fun (w, r) -> captured f32 w r) (x, x) in
  let case (type n m w e) name (narrow : (float, _, _) Nx.t -> (n, m, _) Nx.t)
      (wd : (w, e) Nx.dtype) =
    let n = narrow x in
    let bytes = Nx.numel n * max 1 (Nx.Dtype.bits (Nx.dtype n) / 8) in
    [
      ( (name ^ ", an argument", reference),
        checked (name ^ ", an argument") (fun (_, r) -> captured wd n r) (x, x)
      );
      ( (name ^ ", computed", reference + bytes),
        checked (name ^ ", computed")
          (fun (w, r) -> captured wd (narrow (Nx.mul_s (Nx.sin w) 8.)) r)
          (x, x) );
    ]
  in
  let expected, got =
    List.split
      (List.concat
         [
           case "bool to float32" (fun v -> Nx.greater_s v 0.) f32;
           case "float8_e4m3fn to float16" (Nx.cast Nx.float8_e4m3fn) Nx.float16;
           case "float8_e5m2 to float32" (Nx.cast Nx.float8_e5m2) f32;
           case "bfloat16 to float64" (Nx.cast Nx.bfloat16) f64;
           case "uint8 to float32" (fun v -> Nx.cast Nx.uint8 (Nx.abs v)) f32;
         ])
  in
  equal (list (pair string int)) expected got

(* A scan's output that widens rows of an integer, a float8 or a complex dtype,
   read, takes the bytes of the narrow output cast after the scan. The rows span
   several blocks of 256 bytes at each dtype, so the narrow ones take fewer. *)
let test_widened_kinds () =
  Compiled.here ();
  let row (Widening (nd, wd)) =
    let xs =
      Nx.cast nd
        (Nx.create f64 [| 3; 16; 24 |]
           (Array.init 1152 (fun i -> Float.of_int (i mod 7))))
    in
    let bytes f = host_bytes T.(tensor @-> returns tensor) f xs in
    let widened xs = read Read (scan (fun c x -> (c, Nx.cast wd x)) xs) in
    let narrow xs = read Read (Nx.cast wd (scan (fun c x -> (c, x)) xs)) in
    ( Format.asprintf "%a to %a" Nx.pp_dtype nd Nx.pp_dtype wd,
      (bytes narrow, bytes widened) )
  in
  let rows =
    List.map row
      [
        Widening (Nx.int8, Nx.int32);
        Widening (Nx.uint8, Nx.int32);
        Widening (Nx.int16, Nx.int64);
        Widening (Nx.float8_e4m3fn, f32);
        Widening (Nx.float8_e5m2, Nx.float16);
        Widening (Nx.complex64, Nx.complex128);
      ]
  in
  equal
    (list (pair string int))
    (List.map (fun (s, (n, _)) -> (s, n)) rows)
    (List.map (fun (s, (_, w)) -> (s, w)) rows)

(* A scan's step that pads a widened row, reads the padded row in its carry and
   stacks it, or stacks it and its transpose, takes the bytes of the same step
   over the narrow row, its outputs cast after the scan: the padded row is
   stored narrow once, and the carry reads its cast. *)
let test_widened_shared () =
  Compiled.here ();
  let pad x = Nx.pad [| (1, 0); (0, 2) |] (Nx.Dtype.zero (Nx.dtype x)) x in
  let bytes f x = host_bytes T.(tensor @-> returns tensor) f x in
  let carried step xs =
    Rune.scan T.tensor T.tensor T.tensor step ~init:(Nx.scalar f32 0.) xs
  in
  let read_carried (c, ys) = Nx.add (Nx.add ys ys) c in
  let carried_wide xs =
    read_carried
      (carried
         (fun c x ->
           let y = pad (Nx.cast f32 (Nx.exp x)) in
           (Nx.maximum c (Nx.max y), y))
         xs)
  in
  let carried_narrow xs =
    let c, ys =
      carried
        (fun c x ->
          let y = pad (Nx.exp x) in
          (Nx.maximum c (Nx.max (Nx.cast f32 y)), y))
        xs
    in
    read_carried (c, Nx.cast f32 ys)
  in
  let twice step xs =
    Rune.scan T.tensor T.tensor
      T.(pair tensor tensor)
      step ~init:(Nx.scalar f32 0.) xs
  in
  let read_twice (_, (a, b)) = Nx.add a (Nx.transpose ~axes:[ 0; 2; 1 ] b) in
  let twice_wide xs =
    read_twice
      (twice
         (fun c x ->
           let y = pad (Nx.cast f32 (Nx.exp x)) in
           (c, (y, Nx.transpose y)))
         xs)
  in
  let twice_narrow xs =
    let c, (a, b) =
      twice
        (fun c x ->
          let y = pad (Nx.exp x) in
          (c, (y, Nx.transpose y)))
        xs
    in
    read_twice (c, (Nx.cast f32 a, Nx.cast f32 b))
  in
  let rows =
    [
      ("carried, 1 row", carried_narrow, carried_wide, bf_rows 1);
      ("carried, 8 rows", carried_narrow, carried_wide, bf_rows 8);
      ("stacked twice", twice_narrow, twice_wide, bf_rows 8);
    ]
  in
  equal
    (list (pair string int))
    (List.map (fun (s, narrow, _, xs) -> (s, bytes narrow xs)) rows)
    (List.map (fun (s, _, wide, xs) -> (s, bytes wide xs)) rows)

(* A remat's gradient of a float32 weight that the remat moves, by each move a
   user calls but a broadcast, whose gradient is a sum, or splits into parts,
   and casts to bfloat16, read by an update, takes the bytes of the gradient of
   a bfloat16 weight cast after: it is stored narrow. So does one that the remat
   casts, then moves, and one of a weight cut across two devices, sliced or
   split into parts along its uncut axis. Returned, it takes the bytes of the
   gradient of a weight the remat reads at float32: it keeps its type. *)
let test_widened_remat () =
  Compiled.here ();
  let bf = Nx.bfloat16 in
  let w = Nx.Rng.normal ~key:(Nx.Rng.key 2) f32 [| 64; 32 |] in
  let wb = Nx.cast bf w in
  let s () = T.(pair tensor tensor @-> returns tensor) in
  let summed f args = Nx.sum (Rune.remat (s ()) f args) in
  let h m =
    Nx.cast bf
      (Nx.Rng.normal ~key:(Nx.Rng.key 3) f32 (Nx.shape (moved ~fill:0. m w)))
  in
  let widened m position (w, h) =
    Rune.grad'
      (fun w ->
        summed
          (fun (w, h) -> Nx.mul (cast_moved ~fill:0. m position bf w) h)
          (w, h))
      w
  in
  let read_narrow =
    [
      (Same, Inner);
      (Transposed, Inner);
      (Flipped, Inner);
      (Sliced, Inner);
      (Strided, Inner);
      (Reshaped, Inner);
      (Padded, Inner);
      (Twice, Inner);
      (Pieces, Inner);
      (Thirds, Inner);
      (Evens_and_one, Inner);
      (Transposed, Outer);
      (Flipped, Outer);
      (Sliced, Outer);
    ]
  in
  let narrow (m, position) =
    let update ((w, wb), h) =
      let g =
        Rune.grad'
          (fun wb ->
            summed (fun (wb, h) -> Nx.mul (moved ~fill:0. m wb) h) (wb, h))
          wb
      in
      Nx.add w (Nx.cast f32 g)
    in
    ( Format.asprintf "%a" pp_move_at (m, position),
      host_bytes
        T.(pair (pair tensor tensor) tensor @-> returns tensor)
        update
        ((w, wb), h m) )
  in
  let wide (m, position) =
    ( Format.asprintf "%a" pp_move_at (m, position),
      host_bytes (s ())
        (fun (w, h) -> Nx.add w (widened m position (w, h)))
        (w, h m) )
  in
  equal ~msg:"read"
    (list (pair string int))
    (List.map narrow read_narrow)
    (List.map wide read_narrow);
  let wc = Nx.place (on Cut) w in
  let hc m = Nx.place (Nx.placement (moved ~fill:0. m wc)) (h m) in
  let bytes s f x = List.map snd (Rune.footprint s f x) in
  let read_cut = [ Strided; Column_pieces; Column_thirds; Evens_and_one ] in
  let narrow_cut m =
    let update ((w, wb), h) =
      let g =
        Rune.grad'
          (fun wb ->
            summed (fun (wb, h) -> Nx.mul (moved ~fill:0. m wb) h) (wb, h))
          wb
      in
      Nx.add w (Nx.cast f32 g)
    in
    ( move_name m,
      bytes
        T.(pair (pair tensor tensor) tensor @-> returns tensor)
        update
        ((wc, Nx.cast bf wc), hc m) )
  in
  let wide_cut m =
    let update (w, h) = Nx.add w (widened m Inner (w, h)) in
    (move_name m, bytes (s ()) update (wc, hc m))
  in
  equal ~msg:"read, cut"
    (list (pair string (list int)))
    (List.map narrow_cut read_cut)
    (List.map wide_cut read_cut);
  (* Returned, the gradient is the result, in float32's four bytes an element
     where bfloat16's take two: stored narrow and cast into the result, it would
     hold both. *)
  let narrow (wb, h) =
    Rune.grad'
      (fun wb -> summed (fun (wb, h) -> Nx.mul (Nx.transpose wb) h) (wb, h))
      wb
  in
  equal ~msg:"returned" int
    (host_bytes (s ()) narrow (wb, h Transposed) + (2 * 64 * 32))
    (host_bytes (s ()) (widened Transposed Inner) (w, h Transposed))

(* A reverse scan whose step casts its row of weights to bfloat16 stacks the
   rows' cotangents as the outputs are: narrow, the widened gradient ending a
   chain the step returns and the scan stacks, whether the step's operations or
   a remat in it compute that gradient. Read by a donated update, each layer's
   gradient takes bfloat16's two bytes an element; returned, it is the result,
   in float32's four, and the step keeps the same values either way. Read, it
   gives eager's bits. *)
let test_widened_scan_gradient () =
  Compiled.here ();
  let bf = Nx.bfloat16 and d = 16 and rows = 8 in
  let layer (w, x) =
    let w = Nx.cast bf w in
    let h = Nx.tanh (Nx.matmul x w) in
    Nx.tanh (Nx.matmul (Nx.mul h h) (Nx.transpose w))
  in
  let rematted (w, x) =
    Rune.remat T.(pair tensor tensor @-> returns tensor) layer (w, x)
  in
  let grad block x ws =
    let forward ws =
      let h, () =
        Rune.scan T.tensor T.tensor T.unit
          (fun x w -> (block (w, x), ()))
          ~init:(Nx.cast bf x) ws
      in
      Nx.sum (Nx.cast f32 h)
    in
    Rune.grad T.tensor forward ws
  in
  let s = T.(pair tensor tensor @-> returns tensor) in
  let x = Nx.ones f32 [| rows; d |] in
  let ws l = Nx.full f32 [| l; d; d |] 0.01 in
  let read block l =
    host_bytes s
      (fun (ws, x) -> Nx.sub ws (Nx.mul_s (grad block x ws) 1e-3))
      (Nx.donate (ws l), x)
  in
  let returned block l =
    host_bytes s (fun (ws, x) -> grad block x ws) (ws l, x)
  in
  let growth f = (f 4 - f 2) / 2 in
  let w = Nx.Rng.normal ~key:(Nx.Rng.key 4) f32 [| 2; d; d |] in
  let negated block ws = Nx.neg (grad block x ws) in
  let steps = [ ("operations", layer); ("a remat", rematted) ] in
  equal ~msg:"the gradient read"
    (list (pair string bits_t))
    (List.map (fun (n, b) -> (n, bits (negated b w))) steps)
    (List.map
       (fun (n, b) ->
         (n, bits (Rune.jit T.(tensor @-> returns tensor) (negated b) w)))
       steps);
  equal ~msg:"returned less read, bytes a layer"
    (list (pair string int))
    (List.map (fun (n, _) -> (n, d * d * (4 - 2))) steps)
    (List.map (fun (n, b) -> (n, growth (returned b) - growth (read b))) steps)

(* A forward scan stacks narrow a widened row its step computes in a remat or in
   a scan, in a scan in a remat, or computes in a scan and also returns as its
   carry: each layer adds one row at bfloat16. A row the scan also stacks as an
   output the function returns adds the row at float32 besides, which reads the
   narrow row's cast. Read, each gives eager's bits. *)
let test_widened_nested_rows () =
  Compiled.here ();
  let bf = Nx.bfloat16 and d = 32 in
  let row w = Nx.cast f32 (Nx.mul_s (Nx.cast bf w) 2.) in
  let scan rows step ~init xs =
    Rune.scan T.tensor T.tensor rows step ~init xs
  in
  let inner w =
    snd (scan T.tensor (fun c r -> (c, row r)) ~init:(Nx.zeros f32 [| d |]) w)
  in
  let remat f w = Rune.remat T.(tensor @-> returns tensor) f w in
  let init = Nx.zeros f32 [| d; d |] in
  let read step ws =
    let c, ys = scan T.tensor step ~init ws in
    Nx.add (Nx.sum c) (Nx.sum (Nx.neg ys))
  in
  let returned step ws =
    let c, (a, b) = scan T.(pair tensor tensor) step ~init ws in
    (a, Nx.add (Nx.sum c) (Nx.sum (Nx.neg b)))
  in
  let s = T.(tensor @-> returns tensor) in
  let sr = T.(tensor @-> returns (pair tensor tensor)) in
  let ws l = Nx.full f32 [| l; d; d |] 0.01 in
  let growth s f = (host_bytes s f (ws 4) - host_bytes s f (ws 2)) / 2 in
  let row_bytes = d * d * 2 in
  let steps =
    [
      ("a remat's", fun c w -> (c, remat row w));
      ("a scan's", fun c w -> (c, inner w));
      ("a remat's scan's", fun c w -> (c, remat inner w));
      ( "a scan's, carried",
        fun _ w ->
          let y = inner w in
          (y, y) );
    ]
  in
  equal ~msg:"read"
    (list (pair string int))
    (List.map (fun (name, _) -> (name, row_bytes)) steps)
    (List.map (fun (name, step) -> (name, growth s (read step))) steps);
  let twice f c w =
    let y = f w in
    (c, (y, y))
  in
  let returned_steps =
    [ ("a remat's", twice (remat row)); ("a scan's", twice inner) ]
  in
  equal ~msg:"returned"
    (list (pair string int))
    (List.map (fun (name, _) -> (name, row_bytes * 3)) returned_steps)
    (List.map
       (fun (name, step) -> (name, growth sr (returned step)))
       returned_steps);
  let w = Nx.Rng.normal ~key:(Nx.Rng.key 4) f32 [| 2; d; d |] in
  let negated step ws = Nx.neg (snd (scan T.tensor step ~init ws)) in
  List.iter
    (fun (name, step) ->
      equal ~msg:(name ^ ": read") bits_t
        (bits (negated step w))
        (bits (Rune.jit s (negated step) w)))
    steps

(* Checks: the first failing check in the order the function made them raises
   its exception, with its data at its first failing index in C order. *)

exception Small of int array * float
exception Signed of int array * int32 * bool

let checked x =
  Nx.check Nx.Ptree.tensor
    (Nx.less x (Nx.scalar_like x 3.))
    x
    (fun i d -> Small (i, Nx.item [] d));
  Nx.check
    Nx.Ptree.(pair tensor tensor)
    (Nx.greater_equal x (Nx.scalar_like x 0.))
    (Nx.cast Nx.int32 x, Nx.isnan x)
    (fun i (n, b) -> Signed (i, Nx.item [] n, Nx.item [] b));
  Nx.neg x

type failure =
  | None_raised
  | Small_at of int list * float
  | Signed_at of int list * int32 * bool
  | Refused of string

let raised f =
  match f () with
  | _ -> None_raised
  | exception Small (i, d) -> Small_at (Array.to_list i, d)
  | exception Signed (i, n, b) -> Signed_at (Array.to_list i, n, b)
  | exception Invalid_argument m -> Refused m

let failure =
  Testable.make
    ~pp:(fun ppf -> function
      | None_raised -> Format.pp_print_string ppf "no failure"
      | Small_at (i, d) ->
          Format.fprintf ppf "Small at [%s] %g"
            (String.concat "; " (List.map string_of_int i))
            d
      | Signed_at (i, n, b) ->
          Format.fprintf ppf "Signed at [%s] %ld %b"
            (String.concat "; " (List.map string_of_int i))
            n b
      | Refused m -> Format.fprintf ppf "Invalid_argument %S" m)
    ~equal:(fun a b ->
      match (a, b) with
      | Small_at (i, d), Small_at (j, e) -> i = j && Float.equal d e
      | _ -> a = b)

let test_checks () =
  Compiled.here ();
  let g = Rune.jit' checked in
  let m xs = Nx.create f32 [| 2; 2 |] xs in
  let at xs = raised (fun () -> g (m xs)) in
  equal ~msg:"passing" bits_t
    (bits (Nx.neg (m [| 1.; 2.; -0.; 2.5 |])))
    (bits (g (m [| 1.; 2.; -0.; 2.5 |])));
  equal ~msg:"the first check's first failure" failure
    (Small_at ([ 1; 0 ], 4.))
    (at [| 1.; 2.; 4.; 5. |]);
  equal ~msg:"the first check that fails, in order" failure
    (Small_at ([ 0; 1 ], 7.))
    (at [| -1.; 7.; 0.; 0. |]);
  equal ~msg:"the second check, its data of two dtypes" failure
    (Signed_at ([ 1; 1 ], -2l, false))
    (at [| 1.; 2.; 0.; -2.5 |]);
  equal ~msg:"one element" failure
    (Small_at ([ 0 ], 9.))
    (raised (fun () -> Rune.jit' checked (Nx.create f32 [| 1 |] [| 9. |])));
  let empty = Nx.create f32 [| 0 |] [||] in
  equal ~msg:"an empty check passes" bits_t
    (bits (Nx.neg empty))
    (bits (g empty));
  (* A check reads its data, so the argument it reads lends nothing. *)
  let x = m [| 1.; 2.; -0.; 2.5 |] in
  let took, y = in_place g x in
  takes ~msg:"read by a check: in place" false took;
  equal bits_t (bits (Nx.neg (m [| 1.; 2.; -0.; 2.5 |]))) (bits y)

(* Checks off the host: a compiled call's checks are one check of the call,
   issued as it returns, as an eager check is. On the host it raises at the
   call; on another set the call returns, and the next wait there raises eager's
   failure. Each test has a set of its own, so that no failure one leaves
   pending reaches another. *)

module Deferred = (val Nx.devices [ Nx_support.memory 1 ])

let scan_checked xs =
  fst
    (Rune.scan'
       ~init:(Nx.zeros_like (Nx.get [ 0 ] xs))
       (fun c r -> (Nx.add c (checked r), Nx.neg c))
       xs)

let host_checked = Rune.jit' checked
let host_scanned = Rune.jit' scan_checked
let off_checked = Rune.jit' checked
let off_scanned = Rune.jit' scan_checked

(* [f x]'s failure, raised by the call or by a wait on its result after it,
   whether the call returned, and the result's bits where nothing failed. A
   later failure still pending on [x]'s set, an eager second check's, is
   raised and set aside, so that the next call starts with none. *)
let settled f x =
  let returned = ref false and out = ref None in
  let failure =
    raised (fun () ->
        let y = f x in
        returned := true;
        Nx.sync y;
        out := Some (bits y))
  in
  let rec drain () =
    match Nx.sync x with
    | () -> ()
    | exception (Small _ | Signed _) -> drain ()
  in
  drain ();
  (failure, !returned, !out)

type deferred_case = { off : bool; xs : float array; scanned : bool }

let deferred_cases =
  let open Gen in
  let passing = [ 1.; 2.; 0.; -0.; 2.5 ] in
  let failing = [ 4.; 5.; -1.; Float.nan ] in
  let any =
    let* n = of_list [ 0; 1; 2; 4 ] in
    array ~size:(constant n) (of_list (passing @ failing))
  in
  (* Elements that pass, then one that fails: [any] fails at its last element
     alone in one case in 14. *)
  let last =
    let* n = of_list [ 1; 3 ] in
    let+ xs = array ~size:(constant n) (of_list passing)
    and+ x = of_list failing in
    Array.append xs [| x |]
  in
  (let* xs = frequency [ (3, any); (1, last) ] in
   let n = Array.length xs in
   let+ off = bool and+ scanned = if n >= 2 then bool else constant false in
   { off; xs; scanned })
  |> with_pp (fun ppf c ->
      Format.fprintf ppf "%s%s [%s]"
        (if c.off then "off the host" else "on the host")
        (if c.scanned then ", in a scan's step" else "")
        (String.concat "; " (Array.to_list (Array.map string_of_float c.xs))))

let law_deferred c =
  Compiled.here ();
  let n = Array.length c.xs in
  let small x = x < 3. and signed x = x >= 0. in
  let first =
    let rec go i =
      if i >= n then None
      else if small c.xs.(i) && signed c.xs.(i) then go (i + 1)
      else Some i
    in
    go 0
  in
  cover "on the host" (not c.off);
  cover "off the host" c.off;
  cover "passing" (n > 0 && first = None);
  cover "failing at the first element" (first = Some 0);
  cover "failing at the last element" (n > 1 && first = Some (n - 1));
  cover "both checks failing"
    (Array.exists (fun x -> not (small x)) c.xs
    && Array.exists (fun x -> not (signed x)) c.xs);
  cover "one element" (n = 1);
  cover "an empty check" (n = 0);
  cover "a check in a scan's step" c.scanned;
  let x = Nx.create f32 (if c.scanned then [| n / 2; 2 |] else [| n |]) c.xs in
  let run f g x =
    let eager = settled f x in
    let before = Rune.evaluations () in
    let jitted = settled g x in
    Compiled.here ();
    equal ~msg:"compiled" int 0 (Rune.evaluations () - before);
    (eager, jitted)
  in
  let (ef, er, eo), (jf, jr, jo) =
    match (c.off, c.scanned) with
    | false, false -> run checked host_checked x
    | false, true -> run scan_checked host_scanned x
    | true, false -> run checked off_checked (Nx.place Deferred.on x)
    | true, true -> run scan_checked off_scanned (Nx.place Deferred.on x)
  in
  cover "the second check, its data of two dtypes"
    (match ef with Signed_at _ -> true | _ -> false);
  equal ~msg:"the failure" failure ef jf;
  equal ~msg:"the results" (option bits_t) eo jo;
  let returns = c.off || ef = None_raised in
  equal ~msg:"eager's call returned" bool returns er;
  equal ~msg:"the call returned" bool returns jr

(* Compiled calls whose checks fail raise at a wait on their set, one per
   wait, the oldest first, the later ones at later waits, as eager checks
   do. *)

module Pending = (val Nx.devices [ Nx_support.memory 1 ])

exception Called of int

let called x =
  Nx.check T.tensor
    (Nx.less x (Nx.scalar_like x 0.))
    x
    (fun _ d -> Called (int_of_float (Nx.item [] d)));
  Nx.neg x

let pending_call = Rune.jit' called
let pending_value = lazy (Nx.place Pending.on (v [| 0. |]))

(* The calls since the last wait, as [(id, fails)] in call order. *)
let pending_calls = ref []

(* Raises every failure pending on the set, so that no program sees
   another's. *)
let rec drain_pending () =
  match Nx.sync (Lazy.force pending_value) with
  | () -> ()
  | exception Called _ -> drain_pending ()

let pending_session = abstract "c" ~release:drain_pending

let pending_commands =
  [
    command "start"
      (Gen.unit @-> makes pending_session)
      (fun () -> pending_calls := [])
      (fun () ->
        Compiled.here ();
        drain_pending ());
    command "call"
      (pending_session ^-> Gen.bool @-> Gen.int_range 0 99 @-> returns unit)
      (fun () fails id -> pending_calls := !pending_calls @ [ (id, fails) ])
      (fun () fails id ->
        let x = if fails then float_of_int id else -1. in
        ignore (pending_call (Nx.place Pending.on (v [| x |]))));
    command "sync"
      (pending_session ^-> returns (option int))
      (fun () ->
        let rec first = function
          | [] -> ([], None)
          | (_, false) :: rest ->
              cover "a wait passes a call before a failing one" (rest <> []);
              first rest
          | (id, true) :: rest ->
              cover "a wait leaves a later failure pending"
                (List.exists snd rest);
              (rest, Some id)
        in
        let left, raised = first !pending_calls in
        pending_calls := left;
        raised)
      (fun () ->
        match Nx.sync (Lazy.force pending_value) with
        | () -> None
        | exception Called id -> Some id);
  ]

(* A check whose flags lie on another set than the program's raises at a wait
   on that set, as eagerly, and a wait on the program's set raises nothing. *)

let test_check_elsewhere () =
  let module Set_a = (val Nx.devices [ Nx_support.memory 2 ]) in
  let module Set_b = (val Nx.devices [ Nx_support.memory 2 ]) in
  let f x =
    let y = Nx.place Set_b.on x in
    Nx.check T.tensor (Nx.less y (Nx.scalar_like y 0.)) y (fun _ _ -> Exit);
    Nx.place Set_a.on (Nx.neg y)
  in
  let x = Nx.place Set_a.on (v [| 1. |]) in
  let on_b = Nx.place Set_b.on (v [| 0. |]) in
  List.iter
    (fun (mode, f) ->
      (* A wait on the program's set returns. *)
      Nx.sync (f x);
      raises ~msg:(mode ^ ": a wait on the flags' set") Exit (fun () ->
          Nx.sync on_b))
    [ ("eager", f); ("jit", Rune.jit' f) ]

(* A sampler's parameter outside its domain, a switch index out of range and an
   iterate still running after [max] steps: compiled, on the host the call
   raises; on another set it returns, and the next wait raises eager's
   message. *)

let test_deferred_failures () =
  Compiled.here ();
  let module Sampled = (val Nx.devices [ Nx_support.memory 1 ]) in
  let compiled msg f =
    let before = Rune.evaluations () in
    let y = f () in
    Compiled.here ();
    equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - before);
    y
  in
  let p = Nx.place Sampled.on (v [| 0.5; 1.5 |]) in
  let key = Nx.Rng.place Sampled.on (Nx.Rng.key 0) in
  let draw p = Nx.Rng.bernoulli ~key p in
  let message = "Nx.Rng.bernoulli: p at [1] is 1.5, not in [0, 1]" in
  let y = draw p in
  raises ~msg:"bernoulli, eagerly" (Invalid_argument message) (fun () ->
      Nx.sync y);
  let y = compiled "bernoulli" (fun () -> Rune.jit' draw p) in
  raises ~msg:"bernoulli, compiled" (Invalid_argument message) (fun () ->
      Nx.sync y);
  let both msg message ~host ~off =
    raises ~msg:(msg ^ ": on the host, at the call") (Invalid_argument message)
      (fun () -> ignore (compiled msg host));
    let y = compiled msg off in
    raises ~msg:(msg ^ ": off the host, at the next wait")
      (Invalid_argument message) (fun () -> Nx.sync y)
  in
  let switched x =
    let i = Nx.cast Nx.int32 (Nx.sum x) in
    Rune.switch T.tensor i [ (fun () -> Nx.neg x); (fun () -> Nx.exp x) ]
  in
  let x = v [| 2. |] in
  both "a switch" "Rune.switch: index 2 outside 0 .. 1"
    ~host:(fun () -> Rune.jit' switched x)
    ~off:(fun () -> Rune.jit' switched (Nx.place Sampled.on x));
  let iterated x =
    Rune.iterate' ~max:3
      ~until:(fun x -> Nx.less (Nx.sum x) (Nx.scalar_like (Nx.sum x) 0.))
      (fun x -> Nx.add x (Nx.scalar_like x 1.))
      x
  in
  let x = v [| 0. |] in
  both "an iterate" "Rune.iterate': until is still false after max = 3 steps"
    ~host:(fun () -> Rune.jit' iterated x)
    ~off:(fun () -> Rune.jit' iterated (Nx.place Sampled.on x))

(* A loop's step that checks, on the host, compiles with the loop: the call
   raises the first failure of the first step that fails, as the steps written
   out raise it. Compiled, a result takes a donated argument's memory, which an
   evaluated program never lends. *)
let test_loop_checks () =
  Compiled.here ();
  let scan xs =
    fst
      (Rune.scan'
         ~init:(Nx.zeros_like (Nx.get [ 0 ] xs))
         (fun c r -> (Nx.add c (checked r), Nx.neg c))
         xs)
  in
  let g = Rune.jit' scan in
  let rows xs = Nx.create f32 [| 3; 2 |] xs in
  let both msg xs =
    equal ~msg failure
      (raised (fun () -> scan (rows xs)))
      (raised (fun () -> g (rows xs)))
  in
  let passing = rows [| 1.; 2.; 0.; 2.5; 1.; 1. |] in
  let lending =
    Rune.jit
      T.(tensor @-> tensor @-> returns (pair tensor tensor))
      (fun w xs -> (Nx.neg w, scan xs))
  in
  let w = v [| 1.; 2. |] in
  let b = Nx.Repr.read ~by:"test" w Nx_array.buffer in
  let nw, y = lending (Nx.donate w) passing in
  let a = Option.get (Nx.Repr.array ~by:"test" nw) in
  equal ~msg:"compiled: the result took the donated memory" memory_t b
    (Nx_array.buffer a);
  equal ~msg:"passing" bits_t (bits (scan passing)) (bits y);
  both "the first step that fails" [| 1.; 2.; -1.; 1.; 7.; 1. |];
  both "the first check that fails in that step" [| 1.; 2.; 5.; -1.; -1.; 9. |];
  both "the second check" [| 1.; 2.; 1.; -2.5; 1.; 9. |];
  let iterate x =
    Rune.iterate' ~max:4
      ~until:(fun x -> Nx.greater (Nx.sum x) (Nx.scalar f32 4.))
      (fun x -> Nx.add (Nx.neg (checked x)) (Nx.scalar_like x 1.))
      x
  in
  let h = Rune.jit' iterate in
  let at xs = Nx.create f32 [| 2 |] xs in
  equal ~msg:"an iterate's step" failure
    (raised (fun () -> iterate (at [| 0.5; -2. |])))
    (raised (fun () -> h (at [| 0.5; -2. |])));
  (* A check reads its data, so a donated argument that a step's or an until's
     check reads lends nothing, where an unchecked loop over it lets it lend. *)
  let lends loop =
    let g =
      Rune.jit' (fun w ->
          ignore (loop w);
          Nx.mul_s w 4.)
    in
    Compiled.here ();
    let w = rows [| 1.; 2.; 0.; 2.5; 1.; 1. |] in
    let b = Nx.Repr.read ~by:"test" w Nx_array.buffer in
    let a = Option.get (Nx.Repr.array ~by:"test" (g (Nx.donate w))) in
    (b, Nx_array.buffer a)
  in
  let scan_with f xs =
    fst (Rune.scan' ~init:(Nx.zeros f32 [| 2 |]) (fun c r -> (f c r, c)) xs)
  in
  let until_with f xs =
    Rune.iterate' ~max:0
      ~until:(fun c -> Nx.all (Nx.less (f c) (Nx.scalar f32 9.)))
      Fun.id xs
  in
  takes ~msg:"an unchecked step lends" true
    (lends (scan_with (fun c r -> Nx.add c r)));
  takes ~msg:"a step's check: no lending" false
    (lends (scan_with (fun c r -> Nx.add c (checked r))));
  takes ~msg:"an unchecked until lends" true (lends (until_with Fun.id));
  takes ~msg:"an until's check: no lending" false (lends (until_with checked))

(* An iterate stops at the first failure of the program, as the steps written
   out stop: one in its step, one before it, or one before it in an enclosing
   step, each starting from a carry its until does not stop. Without that, the
   compiled iterate runs to its max of 10^9 steps, minutes past the test's
   limit. *)
let test_loop_stops () =
  Compiled.here ();
  let at xs = Nx.create f32 [| 2 |] xs in
  let long ~f x =
    Rune.iterate' ~max:1_000_000_000
      ~until:(fun x -> Nx.less (Nx.sum x) (Nx.scalar f32 (-1.)))
      f x
  in
  let step x = Nx.add x (Nx.scalar_like x 1.) in
  let failing x = long ~f:step (checked x) in
  let in_step x = long ~f:(fun x -> step (step (Nx.neg (checked x)))) x in
  let in_scan xs =
    fst
      (Rune.scan' ~init:(Nx.zeros f32 [| 2 |])
         (fun c r -> (Nx.add c (long ~f:step (checked r)), Nx.neg c))
         xs)
  in
  let both msg f x =
    equal ~msg failure
      (raised (fun () -> f x))
      (raised (fun () -> Rune.jit' f x))
  in
  both "a failure before the iterate" failing (at [| -1.; -7. |]);
  both "a failure in its step" in_step (at [| 1.; 2. |]);
  both "a failure in an enclosing step" in_scan
    (Nx.create f32 [| 2; 2 |] [| -1.; -2.; 1.; 2. |])

(* Loops whose steps check, drawn: rows of values that pass or fail each check,
   a check of no element beside them, and an iterate whose until checks too;
   compiled and eager raise the same failure, with its index and data. *)
type checked_loop = { rows : float array array; max : int; stop : float }

let checked_loops =
  let open Gen in
  let value = of_list [ 1.; 2.; 0.; -0.; 2.5; 4.; 5.; -1.; Float.nan ] in
  (let* n = int_range 0 4 in
   let* rows = array ~size:(constant n) (array ~size:(constant 2) value) in
   let+ max = int_range 0 4 and+ stop = of_list [ 0.; 2.; 6.; 50. ] in
   { rows; max; stop })
  |> with_pp (fun ppf c ->
      Format.fprintf ppf "rows [%s], max %d, stop at %g"
        (String.concat "; "
           (Array.to_list
              (Array.map
                 (fun r ->
                   String.concat " "
                     (Array.to_list (Array.map string_of_float r)))
                 c.rows)))
        c.max c.stop)

let law_checked_loop c =
  Compiled.here ();
  let n = Array.length c.rows in
  let xs = Nx.create f32 [| n; 2 |] (Array.concat (Array.to_list c.rows)) in
  let step c r =
    let none = Nx.slice [ Nx.R (0, 0) ] r in
    Nx.check T.tensor (Nx.less none none) none (fun i _ -> Small (i, 0.));
    (Nx.add c (checked r), Nx.neg c)
  in
  let scan xs = fst (Rune.scan' ~init:(Nx.zeros f32 [| 2 |]) step xs) in
  let iterate x =
    Rune.iterate' ~max:c.max
      ~until:(fun x ->
        let s = Nx.sum (Nx.abs x) in
        Nx.check T.tensor
          (Nx.less (Nx.reshape [| 1 |] s) (Nx.scalar f32 30.))
          s
          (fun i d -> Small (i, Nx.item [] d));
        Nx.greater s (Nx.scalar f32 c.stop))
      (fun x -> Nx.add (checked x) (Nx.scalar_like x 1.5))
      x
  in
  let eager = raised (fun () -> scan xs) in
  (* A scan of no row returns its init, of every set, which no program computes:
     that one evaluates. *)
  let compiled ~compiles f x =
    let before = Rune.evaluations () in
    let r = raised (fun () -> Rune.jit' f x) in
    if compiles then begin
      Compiled.here ();
      equal ~msg:"compiled" int 0 (Rune.evaluations () - before)
    end;
    r
  in
  cover "no row" (n = 0);
  cover "a step fails" (eager <> None_raised);
  cover "every step passes" (n > 0 && eager = None_raised);
  equal ~msg:"scan" failure eager (compiled ~compiles:(n > 0) scan xs);
  let x =
    if n = 0 then Nx.create f32 [| 2 |] [| 1.; 0.5 |] else Nx.get [ 0 ] xs
  in
  let e = raised (fun () -> iterate x) in
  cover "an iterate's check fails"
    (match e with Small_at _ | Signed_at _ -> true | _ -> false);
  cover "an iterate reaches max" (match e with Refused _ -> true | _ -> false);
  equal ~msg:"iterate" failure e (compiled ~compiles:true iterate x)

(* The cache

   A call retraces exactly when its key, the abstract value of its arguments,
   differs from every earlier call's of the same compiled function: here its
   shape, at each dtype's own compiled function. A program compiles once per
   variant of its key: the argument's strides, its offset from where its 16
   bytes start, and whether the caller donated it. A trace that raises keeps no
   program, so its key traces again. The model is the set of keys traced and of
   variants compiled; each call answers whether it traced, which the function
   records on the domain that traces it, whether it compiled a variant, which
   [Rune.variants] counts on the calling domain, and its values. On two domains
   one call may trace a key and another, which waited for it, compile its first
   variant, so there the answer leaves variants out. *)

type layout = Contiguous | Transposed | Offset of int

type arg = {
  wide : bool;
  rows : int;
  layout : layout;
  donated : bool;
  value : float;
}

(* The function's trace raises over this many rows. *)
let refused_rows = 3

let pp_arg ppf a =
  Format.fprintf ppf "%s [%d; 2] %s%s %g"
    (if a.wide then "float64" else "float32")
    a.rows
    (match a.layout with
    | Contiguous -> "contiguous"
    | Transposed -> "transposed"
    | Offset k -> Printf.sprintf "at element %d" k)
    (if a.donated then " donated" else "")
    a.value

let args =
  let open Gen in
  (let* wide = bool and+ rows = int_range 1 refused_rows in
   let+ layout =
     frequency
       [
         (2, constant Contiguous);
         (1, constant Transposed);
         (2, map (fun k -> Offset k) (int_range 0 8));
       ]
   and+ donated = bool
   and+ value = float_range (-2.) 2. in
   { wide; rows; layout; donated; value })
  |> with_pp pp_arg

let key a = (a.wide, a.rows)

(* A variant: the key, whether the strides are C order's, the offset in bytes
   from a 16-byte boundary, and donation. A transposed row is in C order: an
   axis of one element has no stride. *)
let variant a =
  let bytes = if a.wide then 8 else 4 in
  let phase = match a.layout with Offset k -> k * bytes mod 16 | _ -> 0 in
  (key a, a.layout = Transposed && a.rows > 1, phase, a.donated)

type model = {
  mutable keys : (bool * int) list;
  mutable variants : ((bool * int) * bool * int * bool) list;
}

let make_arg (type s) (dt : (float, s) Nx.dtype) a =
  let n = a.rows * 2 in
  let x =
    match a.layout with
    | Contiguous -> Nx.create dt [| a.rows; 2 |] (Array.make n a.value)
    | Transposed ->
        Nx.transpose (Nx.create dt [| 2; a.rows |] (Array.make n a.value))
    | Offset k ->
        let flat = Nx.create dt [| k + n |] (Array.make (k + n) a.value) in
        Nx.reshape [| a.rows; 2 |] (Nx.slice [ Nx.R (k, k + n) ] flat)
  in
  if a.donated then Nx.donate x else x

let traced_here = Domain.DLS.new_key (fun () -> false)

type compiled = {
  at32 : Nx.host Nx.float32_t -> Nx.host Nx.float32_t;
  at64 : Nx.host Nx.float64_t -> Nx.host Nx.float64_t;
}

exception Refused

let negated x =
  Domain.DLS.set traced_here true;
  if (Nx.shape x).(0) = refused_rows then raise Refused;
  Nx.neg x

let model ~variants m a =
  let k = key a in
  let traced = not (List.mem k m.keys) in
  if a.rows = refused_rows then (true, false, [||])
  else begin
    if traced then m.keys <- k :: m.keys;
    let v = variant a in
    let compiled = variants && not (List.mem v m.variants) in
    if compiled then m.variants <- v :: m.variants;
    let x =
      if a.wide then a.value else Int32.(float_of_bits (bits_of_float a.value))
    in
    (traced, compiled, Array.make (a.rows * 2) (-.x))
  end

let system_call ~variants g a =
  Domain.DLS.set traced_here false;
  let before = Rune.variants () in
  let values =
    match
      if a.wide then Nx.to_array (g.at64 (make_arg f64 a))
      else Nx.to_array (g.at32 (make_arg f32 a))
    with
    | values -> values
    | exception Refused -> [||]
  in
  (Domain.DLS.get traced_here, variants && Rune.variants () > before, values)

let jit_t = abstract "jit"
let call_t = Testable.triple bool bool (Testable.array float_exact)

let cache_commands ~variants =
  let start () = { keys = []; variants = [] } in
  let system () =
    Compiled.here ();
    { at32 = Rune.jit' negated; at64 = Rune.jit' negated }
  in
  [
    command "start" (Gen.unit @-> makes jit_t) start system;
    command "call"
      (jit_t ^-> args @-> returns call_t)
      (model ~variants) (system_call ~variants);
  ]

(* Maps around a call

   A call's key holds, for each name its trace asked about, the lanes of the map
   of that name around the call, or that none is. [scaled] asks
   [Rune.lane_count] of [around], and of [outer] only inside [around]: a call
   retraces exactly when its lane's shape and the answers to the questions its
   trace asks are new to the compiled function, and gives eager's bits. The
   model is the set of shapes and answers traced. *)

let around = Rune.axis ()
let outer = Rune.axis ()

let scaled x =
  Domain.DLS.set traced_here true;
  match Rune.lane_count around with
  | None -> Nx.neg x
  | Some n -> (
      match Rune.lane_count outer with
      | None -> Nx.mul_s x (Float.of_int (n + 1))
      | Some m -> Nx.mul_s x (Float.of_int ((n + 1) * m)))

(* Where a call runs: the lanes of the map [around] and of the map [outer]
   around it, if any. *)
type place = { inner : int option; outer : int option }

(* A call at [place], of lanes of [rows] elements, all [value]. *)
type placed_call = { place : place; rows : int; value : float }

let pp_placed_call ppf c =
  let map name = function
    | None -> ""
    | Some n -> Printf.sprintf " %s of %d" name n
  in
  Format.fprintf ppf "in%s%s, rows of %d, %g"
    (map "outer" c.place.outer)
    (map "around" c.place.inner)
    c.rows c.value

let some_rows = Gen.(frequency [ (3, constant 1); (1, constant 2) ])

let placed_calls =
  let open Gen in
  let lanes =
    frequency
      [ (2, constant None); (2, constant (Some 1)); (1, constant (Some 2)) ]
  in
  let+ inner = lanes
  and+ outer = frequency [ (1, constant None); (1, constant (Some 2)) ]
  and+ rows = some_rows
  and+ value = float_range (-2.) 2. in
  { place = { inner; outer }; rows; value }

(* Calls in turn: one call, or, an eighth of the time, the calls under which
   [scaled]'s trace asks about [outer] only under an answer about [around]:
   outside every map, then inside [around] of [k] lanes under one answer about
   [outer] and then the other. *)
let placed_runs ~nested =
  let open Gen in
  let one = map (fun c -> [ c ]) placed_calls in
  let shaped =
    let+ k = frequency [ (1, constant 1); (1, constant 2) ]
    and+ first = frequency [ (1, constant None); (1, constant (Some 2)) ]
    and+ rows = some_rows
    and+ value = float_range (-2.) 2. in
    let call inner outer = { place = { inner; outer }; rows; value } in
    let other = match first with None -> Some 2 | Some _ -> None in
    [ call None None; call (Some k) first; call (Some k) other ]
  in
  (if nested then frequency [ (7, one); (1, shaped) ] else one)
  |> with_pp
       (Format.pp_print_list
          ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
          pp_placed_call)

(* The answers [scaled]'s trace gets at [p]: of [outer] only inside
   [around]. *)
let answers p =
  match p.inner with None -> (None, None) | Some _ -> (p.inner, p.outer)

(* The shapes and answers traced, in the order first met. *)
type met = { mutable met : (int * (int option * int option)) list }

let model_placed ~demand m c =
  let key = (c.rows, answers c.place) in
  let met p = List.exists (fun (r, (a, _)) -> r = c.rows && p a) m.met in
  if demand then begin
    let inside = Option.is_some c.place.inner in
    cover "inside after outside" (inside && met Option.is_none);
    cover "outside after inside" ((not inside) && met Option.is_some);
    cover "one lane after none" (c.place.inner = Some 1 && met Option.is_none);
    (* The first trace at the shape asked about [around] alone, and one
       inside [around] asked about [outer] too, answered otherwise. *)
    let first = List.find_opt (fun (r, _) -> r = c.rows) m.met in
    cover "a question asked only under an earlier answer"
      (inside
      && Option.map (fun (_, (a, _)) -> a) first = Some None
      && List.exists
           (fun (r, (a, b)) ->
             r = c.rows && a = c.place.inner && b <> c.place.outer)
           m.met)
  end;
  let traced = not (List.mem key m.met) in
  if traced then m.met <- m.met @ [ key ];
  let lanes = function None -> 1 | Some n -> n in
  let n = lanes c.place.inner * lanes c.place.outer in
  let y =
    match answers c.place with
    | None, _ -> -.c.value
    | Some k, None -> c.value *. Float.of_int (k + 1)
    | Some k, Some j -> c.value *. Float.of_int ((k + 1) * j)
  in
  (traced, Array.make (n * c.rows) y)

let system_placed g c =
  Domain.DLS.set traced_here false;
  (* [g] inside a map of each name with lanes, [outer] outermost, over arrays
     that lead with their lanes. *)
  let map axis lanes (f, shape) =
    match lanes with
    | None -> (f, shape)
    | Some n -> (Rune.vmap' ~axis f, n :: shape)
  in
  let f, shape =
    (g, [ c.rows ]) |> map around c.place.inner |> map outer c.place.outer
  in
  let y = f (Nx.full f64 (Array.of_list shape) c.value) in
  (Domain.DLS.get traced_here, Nx.to_array y)

let scaled_t = abstract "scaled"

let placed_commands ~demand =
  let start () = { met = [] }
  and system () =
    Compiled.here ();
    Rune.jit' scaled
  in
  let results = Testable.(list (pair bool (array float_exact))) in
  [
    command "start" (Gen.unit @-> makes scaled_t) start system;
    command "call"
      (scaled_t ^-> placed_runs ~nested:demand @-> returns results)
      (fun m cs -> List.map (model_placed ~demand m) cs)
      (fun g cs -> List.map (system_placed g) cs);
  ]

(* A mark: a custom rule of no result whose tangent map, inside the map
   [around], adds every lane's tangent of [y], summed, to [marks], and adds
   nothing outside it, where lanes would raise. A loss marks each step of a
   scan, as a library's observation of curvature does. *)
let marks : (float, Nx.float64_elt, 'd) Rune.Total.t = Rune.Total.make ()

let mark =
  Rune.custom_jvp T.tensor T.unit (fun _ ->
      ( (),
        fun dy ->
          if Option.is_some (Rune.lane_count around) then
            Rune.Total.add marks (Nx.sum (Rune.lanes around dy)) ))

let marked xs p =
  let step c r =
    let y = Nx.mul c r in
    mark y;
    (y, y)
  in
  Nx.sum (snd (Rune.scan' step ~init:p xs))

(* The marks of [loss] along each of [dirs]' rows, as the lanes of [around],
   collected around the map. *)
let sketched loss p dirs =
  Rune.Total.collect marks ~init:(Nx.scalar f64 (-0.)) (fun () ->
      Rune.vmap' ~axis:around (fun d -> snd (Rune.jvp' loss p d)) dirs)

(* A loss compiled and called under reverse mode outside every map, then inside
   the map: its trace outside made no mark, and the call inside makes them. *)
let test_mark_after_grad () =
  Compiled.here ();
  let xs = Nx.create f64 [| 1; 2 |] [| 3.; -1. |] in
  let p = v64 [| 1.; 2. |] in
  let dirs = Nx.create f64 [| 3; 2 |] [| 1.; 0.; 0.; 1.; 1.; 1. |] in
  let loss = Rune.jit' (marked xs) in
  let (_, grad), outside =
    Rune.Total.collect marks ~init:(Nx.scalar f64 (-0.)) (fun () ->
        Rune.value_and_grad' loss p)
  in
  equal ~msg:"the gradient" (array float_exact) [| 3.; -1. |] (Nx.to_array grad);
  equal ~msg:"no mark outside the map" bits_t
    (bits (Nx.scalar f64 (-0.)))
    (bits outside);
  (* Each lane's tangent of [y] is its direction times [xs]'s row: [3; 0], [0;
     -1] and [3; -1], summing to 4, which each of the 3 lanes adds. *)
  let _, inside = sketched loss p dirs in
  equal ~msg:"the marks inside the map" (array float_exact) [| 12. |]
    (Nx.to_array (Nx.reshape [| 1 |] inside))

(* A marked loss, compiled, called under [Rune.grad] outside every map and
   inside the map, in either order, gives the uncompiled loss's gradient and
   marks. *)
type sketch = {
  xs : float array array;
  p : float array;
  dirs : float array array;
}

let pp_floats ppf a =
  Format.(pp_print_list ~pp_sep:pp_print_space pp_print_float)
    ppf (Array.to_list a)

let pp_sketch ppf s =
  let rows ppf r =
    Format.(
      pp_print_list ~pp_sep:(fun ppf () -> pp_print_string ppf "; ") pp_floats)
      ppf (Array.to_list r)
  in
  Format.fprintf ppf "xs [%a], p [%a], dirs [%a]" rows s.xs pp_floats s.p rows
    s.dirs

let sketches =
  let open Gen in
  let one_or_more = frequency [ (1, constant 1); (1, int_range 2 3) ] in
  (let* m = int_range 1 3 and+ steps = one_or_more and+ k = one_or_more in
   let value = float_range (-2.) 2. in
   let row = array ~size:(constant m) value in
   let+ xs = array ~size:(constant steps) row
   and+ p = row
   and+ dirs = array ~size:(constant k) row in
   { xs; p; dirs })
  |> with_pp pp_sketch

let matrix rows =
  let n = Array.length rows and m = Array.length rows.(0) in
  Nx.create f64 [| n; m |] (Array.concat (Array.to_list rows))

let law_marks s =
  Compiled.here ();
  cover "one lane" (Array.length s.dirs = 1);
  cover "several lanes" (Array.length s.dirs > 1);
  cover "several steps" (Array.length s.xs > 1);
  let xs = matrix s.xs and p = Nx.create f64 [| Array.length s.p |] s.p in
  let dirs = matrix s.dirs in
  let close = float_rel ~rel:1e-12 ~abs:1e-12 in
  let eager = marked xs in
  let grad loss = Nx.to_array (Rune.grad' loss p) in
  let marks loss =
    Nx.to_array (Nx.reshape [| 1 |] (snd (sketched loss p dirs)))
  in
  let want_grad = grad eager and want_marks = marks eager in
  let outside_first = Rune.jit' (marked xs) in
  equal ~msg:"outside first: the gradient" (array close) want_grad
    (grad outside_first);
  equal ~msg:"outside first: the marks" (array close) want_marks
    (marks outside_first);
  let inside_first = Rune.jit' (marked xs) in
  equal ~msg:"inside first: the marks" (array close) want_marks
    (marks inside_first);
  equal ~msg:"inside first: the gradient" (array close) want_grad
    (grad inside_first);
  equal ~msg:"inside again: the marks" (array close) want_marks
    (marks inside_first)

(* A function that catches lanes' or lane_index's raise outside the map,
   compiled and traced outside, then called inside: the negative answer is in
   its key, so the call inside traces again, as eager's map runs it. *)
let caught_raises =
  let gathered x =
    match Rune.lanes around x with
    | g -> Nx.sum ~axes:[ 0 ] g
    | exception Invalid_argument _ -> Nx.neg x
  in
  let indexed x =
    match Rune.lane_index around x with
    | i -> Nx.add x (Nx.cast f64 i)
    | exception Invalid_argument _ -> Nx.neg x
  in
  [ ("lanes", gathered); ("lane_index", indexed) ]

let law_caught_raise (_, f) =
  Compiled.here ();
  let x = v64 [| 1.; -2. |] in
  let xs = Nx.create f64 [| 3; 2 |] [| 1.; -2.; 0.5; 4.; -0.; 8. |] in
  let g = Rune.jit' f in
  equal ~msg:"outside" bits_t (bits (f x)) (bits (g x));
  equal ~msg:"inside" bits_t
    (bits (Rune.vmap' ~axis:around f xs))
    (bits (Rune.vmap' ~axis:around g xs))

(* Derived programs

   Under a transformation a call is a call of a program derived from its key's,
   once per derivation: its kind, which arguments have a tangent or lanes, their
   abstract values, and the maps the program reads. The model is the set of
   derivations met: a call under a new one derives its program, and reverse mode
   two more (the derivative's part known at the call, and the transpose of the
   rest), the derivative being forward mode's, as the program holds no custom
   rule; a call at a new shape traces. Each result is checked against eager's
   within the compiled sine's bound. *)

type mask = bool * bool
type how = Plain | Jvp of mask | Grad of mask | Map of mask
type derivation = { how : how; n : int }

let pp_mask ppf (a, b) =
  Format.fprintf ppf "%s"
    (match (a, b) with
    | true, true -> "x, y"
    | true, false -> "x"
    | false, true -> "y"
    | false, false -> "none")

let pp_derivation ppf d =
  (match d.how with
  | Plain -> Format.fprintf ppf "plain"
  | Jvp m -> Format.fprintf ppf "jvp along %a" pp_mask m
  | Grad m -> Format.fprintf ppf "grad of %a" pp_mask m
  | Map m -> Format.fprintf ppf "vmap of %a" pp_mask m);
  Format.fprintf ppf " at [%d]" d.n

let derivations =
  let open Gen in
  let mask = of_list [ (true, false); (false, true); (true, true) ] in
  (let* n = int_range 2 3 in
   let+ how =
     frequency
       [
         (1, constant Plain);
         (2, map (fun m -> Jvp m) mask);
         (2, map (fun m -> Grad m) mask);
         (2, map (fun m -> Map m) mask);
       ]
   in
   { how; n })
  |> with_pp pp_derivation

let derived_traced = Domain.DLS.new_key (fun () -> false)

let product x y =
  Domain.DLS.set derived_traced true;
  Nx.mul x (Nx.sin y)

(* [d] of [f] at [x] and [y], as one array. *)
let apply f d x y =
  let pair = T.(pair tensor tensor) in
  let flat = Nx.flatten in
  match d.how with
  | Plain -> f x y
  | Jvp (a, b) -> (
      let ones = Nx.ones f64 [| d.n |] in
      match (a, b) with
      | true, true ->
          snd (Rune.jvp pair T.tensor (fun (x, y) -> f x y) (x, y) (ones, ones))
      | true, false -> snd (Rune.jvp' (fun x -> f x y) x ones)
      | _ -> snd (Rune.jvp' (fun y -> f x y) y ones))
  | Grad (a, b) -> (
      let loss x y = Nx.sum (f x y) in
      match (a, b) with
      | true, true ->
          let gx, gy = Rune.grad pair (fun (x, y) -> loss x y) (x, y) in
          Nx.concatenate ~axis:0 [ gx; gy ]
      | true, false -> Rune.grad' (fun x -> loss x y) x
      | _ -> Rune.grad' (fun y -> loss x y) y)
  | Map (a, b) -> (
      let rows v = Nx.stack ~axis:0 [ v; Nx.neg v ] in
      match (a, b) with
      | true, true ->
          flat
            (Rune.vmap
               T.(pair tensor tensor @-> returns tensor)
               (fun (x, y) -> f x y)
               (rows x, rows y))
      | true, false -> flat (Rune.vmap' (fun x -> f x y) (rows x))
      | _ -> flat (Rune.vmap' (fun y -> f x y) (rows y)))

let derived_call g d =
  let x = Nx.linspace f64 0.5 1.5 d.n and y = Nx.linspace f64 (-1.) 2. d.n in
  Domain.DLS.set derived_traced false;
  let before = Rune.derivations () in
  let got = apply g d x y in
  let made = Rune.derivations () - before in
  let traced = Domain.DLS.get derived_traced in
  (* The compiled sine and its derivatives are exact, elementwise. *)
  equal ~msg:"value" (array float_exact)
    (Nx.to_array (apply product d x y))
    (Nx.to_array got);
  (traced, made)

module Seen = Set.Make (struct
  type t = string * mask * int

  let compare = compare
end)

let derivation_commands =
  let start () = (ref Seen.empty, ref [])
  and model (seen, shapes) d =
    let traced = not (List.mem d.n !shapes) in
    if traced then shapes := d.n :: !shapes;
    let meet k =
      let fresh = not (Seen.mem k !seen) in
      seen := Seen.add k !seen;
      Bool.to_int fresh
    in
    let made =
      match d.how with
      | Plain -> 0
      | Jvp m -> meet ("jvp", m, d.n)
      | Grad m -> meet ("jvp", m, d.n) + (2 * meet ("grad", m, d.n))
      | Map m -> meet ("vmap", m, d.n)
    in
    (traced, made)
  in
  let system () =
    Compiled.here ();
    Rune.jit T.(tensor @-> tensor @-> returns tensor) product
  in
  let fn = abstract "jit" in
  [
    command "start" (Gen.unit @-> makes fn) start system;
    command "call"
      (fn ^-> derivations @-> returns (pair bool int))
      model derived_call;
  ]

(* On two domains a call's derivations may be made by either domain's calls, so
   a call shows whether it traced, and its values. *)
let shared_commands =
  let start () = ref [] in
  let model shapes d =
    let traced = not (List.mem d.n !shapes) in
    if traced then shapes := d.n :: !shapes;
    traced
  in
  let system () =
    Compiled.here ();
    Rune.jit T.(tensor @-> tensor @-> returns tensor) product
  in
  let fn = abstract "jit" in
  [
    command "start" (Gen.unit @-> makes fn) start system;
    command "call"
      (fn ^-> derivations @-> returns bool)
      model
      (fun g d -> fst (derived_call g d));
  ]

(* A program reading a map's lane index, mapped under a map of another name
   inside that map and under the map itself inside another: equal masks, lanes
   and shapes, so only the name read tells the derivations apart. *)
let test_named_maps () =
  Compiled.here ();
  let a = Rune.axis () and b = Rune.axis () in
  let f x = Nx.add x (Nx.cast f64 (Rune.lane_index a x)) in
  let g = Rune.jit' f in
  let xs = Nx.reshape [| 2; 2; 2 |] (Nx.arange_f f64 0. 8. 1.) in
  let nested f ~outer ~inner =
    Rune.vmap' ~axis:outer (fun x -> Rune.vmap' ~axis:inner f x) xs
  in
  let check outer inner =
    equal
      ~msg:
        (if inner == a then "the map read inside" else "the map read outside")
      bits_t
      (bits (nested f ~outer ~inner))
      (bits (nested g ~outer ~inner))
  in
  check a b;
  check b a;
  check a b

(* A program that stacks a map's lanes is traced again where that map's lanes
   change, once per lane count, and each call runs its count's program: one
   repeated, one met again after another, one new. *)
let test_map_lanes () =
  Compiled.here ();
  let a = Rune.axis () in
  let traces = ref 0 in
  let f x = Nx.sum ~axes:[ 0 ] (Rune.lanes a x) in
  let g =
    Rune.jit' (fun x ->
        incr traces;
        f x)
  in
  List.iter
    (fun n ->
      let m = Float.of_int (3 * n) in
      let xs = Nx.reshape [| n; 3 |] (Nx.arange_f f64 0. m 1.) in
      equal bits_t
        (bits (Rune.vmap' ~axis:a f xs))
        (bits (Rune.vmap' ~axis:a g xs)))
    [ 2; 3; 3; 2; 4; 3; 2 ];
  equal ~msg:"one trace per lane count" int 3 !traces

(* Two systhreads of one domain meeting a new key: the second waits for the
   first's trace, and [f] runs once. The first's trace starts the second and
   waits until it is about to call, so that the second calls while the trace
   runs: the first resumes once the second blocks, unless the runtime's tick
   switches threads in the few microseconds before the second's call, which then
   finds the value made. Either order gives one trace. *)
let test_threads () =
  Compiled.here ();
  let traces = Atomic.make 0 in
  let m = Mutex.create () and c = Condition.create () and ready = ref false in
  let x = Nx.create f64 [| 2 |] [| 3.; -0. |] in
  let g = ref (fun y -> y) and second = ref None and thread = ref None in
  let call () =
    Mutex.protect m (fun () ->
        ready := true;
        Condition.signal c);
    second := Some (!g x)
  in
  g :=
    Rune.jit' (fun y ->
        if Atomic.fetch_and_add traces 1 = 0 then begin
          thread := Some (Thread.create call ());
          Mutex.protect m (fun () ->
              while not !ready do
                Condition.wait c m
              done)
        end;
        Nx.mul y y);
  let first = !g x in
  Option.iter Thread.join !thread;
  equal ~msg:"one trace" int 1 (Atomic.get traces);
  equal bits_t (bits (Nx.mul x x)) (bits first);
  equal bits_t (bits (Nx.mul x x)) (bits (Option.get !second))

(* The function runs once per key, whatever is derived from it. *)
let test_once_per_key () =
  Compiled.here ();
  let traces = ref 0 in
  let g =
    Rune.jit' (fun x ->
        incr traces;
        Nx.mul x (Nx.sin x))
  in
  let x = Nx.linspace f64 0. 1. 3 in
  let xs = Nx.reshape [| 2; 3 |] (Nx.linspace f64 0. 1. 6) in
  let sum f x = Nx.sum (f x) in
  ignore (g x);
  ignore (Rune.jvp' g x x);
  ignore (Rune.grad' (sum g) x);
  ignore (Rune.grad' (sum (Rune.grad' (sum g))) x);
  ignore (Rune.vmap' (Rune.grad' (sum g)) xs);
  ignore (Rune.jit' (Rune.grad' (sum g)) x);
  ignore (Rune.jacfwd' (Rune.grad' (sum g)) x);
  equal ~msg:"one key" int 1 !traces;
  ignore (Rune.vmap' g xs);
  equal ~msg:"a map over arguments of the key's forms" int 1 !traces

(* Under an enclosing jit, a derived call is staged: the printed program calls
   no other. *)
let test_inlined () =
  Compiled.here ();
  let g = Rune.jit' (fun x -> Nx.mul x (Nx.sin x)) in
  let f x = Rune.grad' (fun x -> Nx.sum (g x)) x in
  let x = Nx.linspace f64 0. 1. 3 in
  let printed =
    Format.asprintf "%a" Rune.pp_program (Rune.program T.tensor T.tensor f x)
  in
  not_contains ~msg:"calls" ~sub:"call" printed;
  equal (array float_exact)
    (Nx.to_array (Rune.grad' (fun x -> Nx.sum (Nx.mul x (Nx.sin x))) x))
    (Nx.to_array (Rune.jit' f x))

(* A scan's step inlines a call over its variables: the map around the scan
   answers the lane index that the call's program reads, as it answers the
   step's own. *)
let test_inlined_in_step () =
  Compiled.here ();
  let a = Rune.axis () in
  let lane x = Nx.add x (Nx.cast f64 (Rune.lane_index a x)) in
  let g = Rune.jit' lane in
  let xs = Nx.reshape [| 2; 3 |] (Nx.linspace f64 0. 1. 6) in
  let run f x =
    fst
      (Rune.scan'
         (fun c r -> (Nx.mul (f c) r, Nx.neg c))
         ~init:x
         (Nx.reshape [| 3; 1 |] x))
  in
  equal bits_t
    (bits (Rune.vmap' ~axis:a (run lane) xs))
    (bits (Rune.vmap' ~axis:a (run g) xs))

(* Under reverse mode, the part of a compiled call computed at the call returns
   the residuals it computes, and the rest reads an argument, which the caller
   holds, as it is: a pullback over the call holds the bytes the call's result
   does, where it would hold a copy of the argument too. *)
let test_forwarded () =
  Compiled.here ();
  let host = Rig.host in
  let n = 65536 in
  let w = Nx.full f32 [| n |] 0.5 in
  let f x = Nx.mul (Nx.mul x x) w in
  let x = Nx.linspace f32 (-1.) 1. n in
  (* The bytes [keep ()] holds, with a compiled function of its own, whose
     program keeps its last call's buffers; after one uncounted run. *)
  let held keep =
    ignore (Sys.opaque_identity (keep ()));
    let before = Memory.settled host in
    let kept = keep () in
    let held = Memory.settled host - before in
    ignore (Sys.opaque_identity kept);
    held
  in
  let calls = Rune.evaluations () in
  let both f =
    let plain =
      held (fun () ->
          let g = Rune.jit' f in
          (g, g x))
    in
    let pullback =
      held (fun () ->
          let g = Rune.jit' f in
          (g, Rune.vjp' g x))
    in
    (plain, pullback)
  in
  (* What a buffer of the result's size holds: its bytes and, on Windows, whose
     C library gives no page-aligned memory that [free] releases, the padding
     that aligns it. *)
  let result = held (fun () -> Rig.Buffer.create host (4 * n)) in
  let plain, pullback = both f in
  equal ~msg:"the result" int result plain;
  equal ~msg:"the result and the pullback" int plain pullback;
  Compiled.here ();
  equal ~msg:"evaluated calls" int 0 (Rune.evaluations () - calls);
  ignore (Sys.opaque_identity (x, w))

(* Under reverse mode a compiled call keeps a value its tangent reads through
   movements as the fewest bytes they pass through: a pullback holds what the
   call does and that value. Of [c] and [y], an argument: a product of [c] with
   [y]'s transpose keeps nothing, [y] read where it lies; with [s = sin y] and
   [s]'s transpose, [s]; with the first row of [s], the row; with its rows 0 to
   23 and 8 to 31, [s]; with the transpose of an array the function captures,
   nothing. Each count is of a compiled function of its own, whose program keeps
   its last call's buffers. *)
let test_moved_kept () =
  Compiled.here ();
  let m = 32 in
  let x = Nx.place Memory.On.on (Nx.ones f32 [| m; m |]) in
  let y = Nx.place Memory.On.on (Nx.full f32 [| m; m |] 0.5) in
  let w = Nx.place Memory.On.on (Nx.full f32 [| m; m |] 0.25) in
  let call body =
    Memory.held (fun () ->
        let g = Rune.jit (pair_fn ()) body in
        (g, g x y))
  in
  let pullback body =
    Memory.held (fun () ->
        let g = Rune.jit (pair_fn ()) body in
        (g, Rune.vjp' (fun c -> g c y) x))
  in
  let extra body = pullback body - call body in
  equal ~msg:"an argument's transpose" int 0
    (extra (fun c y -> Nx.mul c (Nx.transpose y)));
  equal ~msg:"a value and its transpose" int
    (4 * m * m)
    (extra (fun c y ->
         let s = Nx.sin y in
         Nx.add (Nx.mul c s) (Nx.mul c (Nx.transpose s))));
  (* The call stores the row too, beside its result, so the count is the
     pullback's: the result and the row. *)
  equal ~msg:"a row of a value" int
    (4 * ((m * m) + m))
    (pullback (fun c y -> Nx.mul c (Nx.slice [ Nx.R (0, 1) ] (Nx.sin y))));
  let part a b v = Nx.slice [ Nx.R (a, b) ] v in
  equal ~msg:"two overlapping slices of a value" int
    (4 * m * m)
    (extra (fun c y ->
         let s = Nx.sin y in
         Nx.add
           (Nx.pad [| (0, 8); (0, 0) |] 0. (Nx.mul (part 0 24 c) (part 0 24 s)))
           (Nx.pad [| (8, 0); (0, 0) |] 0. (Nx.mul (part 8 32 c) (part 8 32 s)))));
  equal ~msg:"a captured array's transpose" int 0
    (extra (fun c y -> Nx.add (Nx.mul c (Nx.transpose w)) y));
  (* In a scan's step that computes [s = exp (r * w)] from its row [r] and calls
     a compiled function of the carry and [s], the scan keeps what the call
     reads of [s], at the fewest bytes, besides what a call holds. *)
  let rows = 8 in
  let xs = Nx.place Memory.On.on (Nx.full f32 [| rows; m; m |] 0.25) in
  let in_scan body =
    Memory.held (fun () ->
        let g = Rune.jit (pair_fn ()) body in
        let step c r = (g c (Nx.exp (Nx.mul r w)), ()) in
        ( g,
            Rune.vjp'
              (fun c ->
                fst (Rune.scan T.tensor T.tensor T.unit step ~init:c xs))
              x ))
  in
  let call_alone =
    Memory.held (fun () ->
        let g = Rune.jit (pair_fn ()) (fun c s -> Nx.mul c s) in
        (g, g x y))
  in
  let bytes e = (4 * rows * e) + call_alone in
  equal ~msg:"in a scan, a computed value's row, broadcast" int (bytes m)
    (in_scan (fun c s -> Nx.mul c (Nx.broadcast_to [| m; m |] (part 0 1 s))));
  equal ~msg:"in a scan, a computed value's half" int
    (bytes (m * m / 2))
    (in_scan (fun c s ->
         Nx.concatenate ~axis:0
           [ Nx.mul (part 0 16 c) (part 0 16 s); part 16 32 c ]));
  ignore (Sys.opaque_identity (x, y, w, xs))

(* A compiled function of [c] and [x] whose result multiplies [c] by [x], or its
   square, moved to [c]'s shape: its gradient is the function's. *)
type moved = {
  mv : Movements.t;
  square : bool;
  m : int;
  c : float array;
  x : float array;
}

let pp_moved ppf c =
  Format.fprintf ppf "%a of %s, m %d" Movements.pp c.mv
    (if c.square then "a square" else "an argument")
    c.m

let moved_cases =
  let open Gen in
  let elements = of_list Movements.elements in
  (let* mv = of_list Movements.all
   and+ square = bool
   and+ m = of_list [ 0; 1; 3 ] in
   let+ c = array ~size:(constant (m * m)) elements
   and+ x =
     array
       ~size:(constant (Array.fold_left ( * ) 1 (Movements.source m mv)))
       elements
   in
   { mv; square; m; c; x })
  |> with_pp pp_moved

let moved_f mv square m c x =
  let x = if square then Nx.mul x x else x in
  Nx.add (Nx.sum (Nx.mul c (Movements.apply m mv x))) (Nx.sum (Nx.mul x x))

let moved_calls =
  List.concat_map
    (fun mv ->
      List.concat_map
        (fun square ->
          List.map
            (fun m ->
              ((mv, square, m), Rune.jit (pair_fn ()) (moved_f mv square m)))
            [ 0; 1; 3 ])
        [ false; true ])
    Movements.all

let law_moved c =
  Compiled.here ();
  List.iter
    (fun mv -> cover (Format.asprintf "%a" Movements.pp mv) (c.mv = mv))
    Movements.all;
  cover "an empty value" (c.m = 0);
  let args =
    ( Nx.create f64 [| c.m; c.m |] c.c,
      Nx.create f64 (Movements.source c.m c.mv) c.x )
  in
  let p = T.(pair tensor tensor) in
  let grad f = Rune.grad p (fun (c, x) -> f c x) args in
  let g = List.assoc (c.mv, c.square, c.m) moved_calls in
  let (rc, rx), (gc, gx) = (grad (moved_f c.mv c.square c.m), grad g) in
  equal ~msg:"c" bits_t (bits rc) (bits gc);
  equal ~msg:"x" bits_t (bits rx) (bits gx)

(* A donated argument that the linear part of a compiled call reads is consumed
   by the part computed at the call, which returns it for the pullback, as one
   handle at one argument or at two. *)
let test_forwarded_donation () =
  Compiled.here ();
  let g = Rune.jit (pair_fn ()) (fun x w -> Nx.mul x w) in
  let x = fresh [| 1.; 2.; -0.5 |] in
  let w = fresh [| 3.; -0.5; 0.25 |] in
  let y, pb = Rune.vjp' (fun x -> g x (Nx.donate w)) x in
  equal bits_t (bits (fresh [| 3.; -1.; -0.125 |])) (bits y);
  equal bits_t
    (bits (fresh [| 3.; -0.5; 0.25 |]))
    (bits (pb (fresh [| 1.; 1.; 1. |])));
  dead w;
  let g3 =
    Rune.jit
      T.(tensor @-> tensor @-> tensor @-> returns tensor)
      (fun x a b -> Nx.mul x (Nx.mul a b))
  in
  let h = Nx.donate (fresh [| 3.; -0.5; 0.25 |]) in
  let _, pb = Rune.vjp' (fun x -> g3 x h h) x in
  equal ~msg:"one handle at two arguments" bits_t
    (bits (fresh [| 9.; 0.25; 0.0625 |]))
    (bits (pb (fresh [| 1.; 1.; 1. |])));
  (* Each of [a] and [b] a residual, one handle returned for both. *)
  let g3 =
    Rune.jit
      T.(tensor @-> tensor @-> tensor @-> returns tensor)
      (fun x a b -> Nx.add (Nx.mul x a) (Nx.mul x b))
  in
  let h = Nx.donate (fresh [| 3.; -0.5; 0.25 |]) in
  let _, pb = Rune.vjp' (fun x -> g3 x h h) x in
  equal ~msg:"one handle at two residuals" bits_t
    (bits (fresh [| 6.; -1.; 0.5 |]))
    (bits (pb (fresh [| 1.; 1.; 1. |])))

(* Compositions of transformations around a compiled call give eager's values,
   the compiled sine and cosine within their bounds. *)
let test_compositions () =
  Compiled.here ();
  let close ~msg a b =
    equal ~msg
      (array (float_rel ~rel:1e-13 ~abs:1e-13))
      (Nx.to_array (Nx.flatten a))
      (Nx.to_array (Nx.flatten b))
  in
  let f x = Nx.mul (Nx.sin x) (Nx.cos (Nx.mul x x)) in
  let g = Rune.jit' f in
  let sum h x = Nx.sum (h x) in
  let x = Nx.linspace f64 (-1.) 1.5 4 in
  let xs = Nx.reshape [| 3; 4 |] (Nx.linspace f64 (-1.) 2. 12) in
  let both msg t = close ~msg (t f) (t g) in
  both "grad of grad" (fun f -> Rune.grad' (sum (Rune.grad' (sum f))) x);
  both "jvp of grad" (fun f -> snd (Rune.jvp' (Rune.grad' (sum f)) x x));
  both "grad of jvp" (fun f ->
      Rune.grad' (fun x -> Nx.sum (snd (Rune.jvp' f x x))) x);
  both "jacfwd of grad" (fun f -> Rune.jacfwd' (Rune.grad' (sum f)) x);
  both "jacrev" (fun f -> Rune.jacrev' f x);
  both "vmap of grad" (fun f -> Rune.vmap' (Rune.grad' (sum f)) xs);
  both "grad of vmap" (fun f -> Rune.grad' (sum (Rune.vmap' f)) xs);
  both "vjp applied twice" (fun f ->
      let _, pb = Rune.vjp' f x in
      Nx.add (pb x) (pb (Nx.neg x)));
  both "linearize" (fun f ->
      let _, l = Rune.linearize T.tensor T.tensor f x in
      Nx.add (l x) (l (Nx.ones f64 [| 4 |])));
  both "linear_transpose" (fun f ->
      let l =
        Rune.linear_transpose T.tensor T.tensor (fun v -> Nx.mul v (f x)) x
      in
      l x);
  let remat = Rune.remat T.(tensor @-> returns tensor) f in
  close ~msg:"grad of a remat in a jit"
    (Rune.grad' (sum f) x)
    (Rune.grad' (sum (Rune.jit' remat)) x);
  (* Lanes and lane indices through a derived transpose. *)
  let a = Rune.axis () in
  let laned x =
    Nx.mul (f x)
      (Nx.add (Nx.cast f64 (Rune.lane_index a x)) (Nx.sum (Rune.lanes a x)))
  in
  let lg = Rune.jit' laned in
  close ~msg:"vmap of grad, reading the map"
    (Rune.vmap' ~axis:a (Rune.grad' (sum laned)) xs)
    (Rune.vmap' ~axis:a (Rune.grad' (sum lg)) xs);
  close ~msg:"grad of vmap, reading the map"
    (Rune.grad' (sum (Rune.vmap' ~axis:a laned)) xs)
    (Rune.grad' (sum (Rune.vmap' ~axis:a lg)) xs);
  (* An addition counts once per execution, under each derivation. *)
  let t = Rune.Total.make () in
  let adding f x =
    Rune.Total.add t (Nx.sum (Nx.mul x x));
    f x
  in
  let collected h =
    let zero = Nx.scalar f64 0. in
    snd (Rune.Total.collect t ~init:zero (fun () -> ignore (h ())))
  in
  let totals msg h =
    close ~msg
      (collected (fun () -> h (adding f)))
      (collected (fun () -> h (Rune.jit' (adding f))))
  in
  totals "a total under jvp" (fun f -> Rune.jvp' f x x);
  totals "a total under grad" (fun f -> Rune.grad' (sum f) x);
  totals "a total under vmap" (fun f -> Rune.vmap' f xs)

(* An operation whose result needs no element of its operand computes beside it,
   so a compiled function stages it over a captured operand and gives eager's
   bits. *)
let test_shortcut_captures () =
  Compiled.here ();
  let c = Nx.place Nx.Host.on (Nx.full f64 [| 2; 3; 3 |] 2.) in
  let ints = Nx.create Nx.int32 [| 3 |] [| 1l; 2l; 3l |] in
  let x = Nx.place Nx.Host.on (Nx.ones f64 [| 3 |]) in
  let f x =
    Nx.add
      (Nx.sum ~axes:[ 0; 1 ] (Nx.matrix_power c 0))
      (Nx.where (Nx.isinf ints) x (Nx.neg x))
  in
  equal bits_t (bits (f x)) (bits (Rune.jit' f x))

(* A compiled call inside a remat's function, a loop's step or a custom rule
   stays a call, which runs compiled where the construct evaluates its program:
   the construct gives its function's bits, the compiled running sum's, which
   combines its terms in another order than eager's, over its arguments and
   its captures alike. *)
let test_calls_stay () =
  let s x = Nx.cumsum (Nx.mul x x) in
  let g = Rune.jit' s in
  let host x = Nx.place Nx.Host.on x in
  let x = host (Nx.linspace f64 (-3.) 3. 1024) in
  let c = host (Nx.linspace f64 0. 7. 1024) in
  let f x = Nx.add (g x) (g c) in
  Compiled.here ();
  not_equal ~msg:"the compiled running sum differs from eager's here" bits_t
    (bits (s x))
    (bits (g x));
  let expected = bits (f x) in
  let r = Rune.remat T.(tensor @-> returns tensor) f in
  equal ~msg:"remat" bits_t expected (bits (r x));
  let rows = Nx.reshape [| 1; 1024 |] x in
  let scanned =
    fst (Rune.scan' (fun _ r -> (f r, Nx.neg r)) ~init:(Nx.zeros_like x) rows)
  in
  equal ~msg:"a scan's step" bits_t expected (bits scanned);
  let rule = Rune.custom_jvp T.tensor T.tensor (fun x -> (f x, fun dx -> dx)) in
  equal ~msg:"a custom rule" bits_t expected (bits (rule x))

(* Totals in a compiled loop: each step's additions chained from the running
   total in turn, as eagerly, bit for bit for exact functions; a loop of no step
   leaves the running total, a negative zero included. *)
let test_loop_totals () =
  Compiled.here ();
  let t = Rune.Total.make () and u = Rune.Total.make () in
  let rows n =
    Nx.place Nx.Host.on
      (Nx.reshape [| n; 3 |] (Nx.linspace f64 (-1.) 1. (3 * n)))
  in
  let scan xs =
    fst
      (Rune.scan' ~init:(Nx.zeros f64 [| 3 |])
         (fun c r ->
           Rune.Total.add t (Nx.sum (Nx.mul r r));
           Rune.Total.add u (Nx.mul_s r 0.1);
           let inner, _ =
             Rune.scan' ~init:c
               (fun d s ->
                 Rune.Total.add t (Nx.sum (Nx.abs s));
                 (Nx.add d s, Nx.neg d))
               (Nx.reshape [| 3; 1 |] r)
           in
           (Nx.add c inner, Nx.neg c))
         xs)
  in
  let iterate x =
    Rune.iterate' ~max:20
      ~until:(fun x ->
        Rune.Total.add t (Nx.sum x);
        Nx.less (Nx.sum (Nx.abs x)) (Nx.scalar f64 0.1))
      (fun x ->
        Rune.Total.add u (Nx.neg x);
        Nx.mul_s x 0.5)
      x
  in
  let collected f x =
    let zero = Nx.scalar f64 (-0.) and zu = Nx.full f64 [| 3 |] (-0.) in
    let (y, a), b =
      Rune.Total.collect u ~init:zu (fun () ->
          Rune.Total.collect t ~init:zero (fun () -> f x))
    in
    (bits y, bits a, bits b)
  in
  (* A scan of no row returns its init, here of every set, which no program
     computes: that one is evaluated. *)
  let same ?(compiles = true) msg f x =
    let before = Rune.evaluations () in
    let compiled = collected (Rune.jit' f) x in
    if compiles then begin
      Compiled.here ();
      equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - before)
    end;
    equal ~msg (Testable.triple bits_t bits_t bits_t) (collected f x) compiled
  in
  same "scan" scan (rows 4);
  same ~compiles:false "no row" scan (rows 0);
  same "iterate" iterate (v64 [| 1.; -2.; 0.5 |]);
  same "iterate of no step" iterate (v64 [| 0.; 0.01; 0. |])

(* A loop's step that runs an iterate compiles whole: the inner loop's failure
   after its steps is a check of the outer step's. *)
let test_nested_iterate () =
  Compiled.here ();
  let halve x = Nx.mul_s x 0.5 in
  let small x = Nx.less (Nx.sum (Nx.abs x)) (Nx.scalar f64 0.01) in
  let scan xs =
    fst
      (Rune.scan' ~init:(Nx.zeros f64 [| 3 |])
         (fun c r ->
           let d = Rune.iterate' ~max:12 ~until:small halve (Nx.add r c) in
           (Nx.add c d, d))
         xs)
  in
  let xs =
    Nx.place Nx.Host.on (Nx.reshape [| 2; 3 |] (Nx.linspace f64 (-1.) 1. 6))
  in
  let before = Rune.evaluations () in
  let y = Rune.jit' scan xs in
  Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before);
  equal bits_t (bits (scan xs)) (bits y);
  let big = Nx.mul_s xs 1e6 in
  invalid ~sub:"Rune.iterate': until is still false after max = 12 steps"
    (fun () -> Rune.jit' scan big)

(* The loops a derivative or a map makes of an iterate compile: under jvp, and
   under a map whose lanes stop together, with eager's values and the first
   failure of the steps written out. *)
let test_derived_iterates () =
  Compiled.here ();
  let double x = Nx.mul_s x 2. in
  let large x = Nx.greater_s (Nx.sum x) 50. in
  let iterate x = Rune.iterate' ~max:8 ~until:large double x in
  let jvp x = Rune.jvp' iterate x (Nx.ones_like x) in
  let x = Nx.place Nx.Host.on (v64 [| 1.; 0.5 |]) in
  let compiled msg f x =
    let before = Rune.evaluations () in
    let y = f x in
    Compiled.here ();
    equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - before);
    y
  in
  let y, t =
    compiled "jvp" (Rune.jit T.(tensor @-> returns (pair tensor tensor)) jvp) x
  in
  let y', t' = jvp x in
  equal ~msg:"jvp value" bits_t (bits y') (bits y);
  equal ~msg:"jvp tangent" bits_t (bits t') (bits t);
  (* A count no lane reads stops every lane at once. *)
  let counted x =
    fst
      (Rune.iterate
         T.(pair tensor tensor)
         ~max:8
         ~until:(fun (_, k) -> Nx.greater_equal_s k 3.)
         (fun (x, k) -> (double x, Nx.add_s k 1.))
         (x, Nx.place Nx.Host.on (Nx.scalar f64 0.)))
  in
  let xs =
    Nx.place Nx.Host.on (Nx.reshape [| 2; 2 |] (v64 [| 1.; 2.; 3.; 4. |]))
  in
  equal ~msg:"vmap" bits_t
    (bits (Rune.vmap' counted xs))
    (bits (compiled "vmap" (Rune.jit' (Rune.vmap' counted)) xs));
  (* A check in the step fails at its fifth step, before [max] does. *)
  let checked x =
    Rune.iterate' ~max:6
      ~until:(fun x -> Nx.greater_s (Nx.sum x) 1e9)
      (fun x ->
        Nx.check T.tensor (Nx.less_s x 10.) x (fun _ _ -> Exit);
        double x)
      x
  in
  let jvp_checked x = snd (Rune.jvp' checked x (Nx.ones_like x)) in
  raises Exit (fun () -> jvp_checked x);
  let before = Rune.evaluations () in
  raises Exit (fun () -> Rune.jit' jvp_checked x);
  invalid ~sub:"until is still false after max = 6 steps" (fun () ->
      Rune.jit' jvp_checked (Nx.mul_s x 1e-3));
  Compiled.here ();
  equal ~msg:"checked: compiled" int 0 (Rune.evaluations () - before)

(* A loop reads a value the program stores where it lies, as it reads an
   argument: a scan's rows and a switch's captures, a mask that two operations
   read, take no more memory than an argument [z] read in their place and the
   mask stored once, a byte an element. Each call gives eager's values. *)
let test_loop_reads_stored () =
  Compiled.here ();
  let x = Nx.create f32 [| 64; 64 |] (Array.init 4096 Float.of_int) in
  let z =
    Nx.create f32 [| 64; 64 |]
      (Array.init 4096 (fun i -> Float.of_int (i mod 7)))
  in
  let k = Nx.Rng.key 5 in
  let scanned v =
    snd
      (Rune.scan T.tensor T.tensor T.tensor
         (fun c r -> (c, Nx.mul_s r 2.))
         ~init:(Nx.scalar f32 0.) v)
  in
  let switched v =
    let i = Nx.cast Nx.int32 (Nx.greater_s (Nx.sum v) 1e30) in
    Rune.switch T.tensor i
      [ (fun () -> Nx.mul_s v 3.); (fun () -> Nx.add_s v 1.) ]
  in
  let s =
    T.(pair Nx.Rng.ptree (pair tensor tensor) @-> returns (pair tensor tensor))
  in
  let bytes f =
    let on_host (r, _) = Rig.equal r Rig.host in
    snd (List.find on_host (Rune.footprint s f (k, (x, z))))
  in
  (* The product of [x] and a mask, and [read] over the mask or over [z]. *)
  let over read ~mask (k, (x, z)) =
    let m = Nx.cast f32 (Nx.Rng.bernoulli ~key:k (Nx.full_like x 0.9)) in
    let y = Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m) in
    (y, read (if mask then m else z))
  in
  List.iter
    (fun (name, read) ->
      let f = over read ~mask:true in
      let ey, er = f (k, (x, z)) and y, r = Rune.jit s f (k, (x, z)) in
      equal ~msg:(name ^ ": the product") bits_t (bits ey) (bits y);
      equal ~msg:name bits_t (bits er) (bits r);
      at_most ~msg:(name ^ ": the footprint") int
        ~than:(bytes (over read ~mask:false) + Rig.allocation Rig.host 4096)
        (bytes f))
    [ ("a scan's rows", scanned); ("a switch's captures", switched) ]

(* A call under jvp derives apart for which totals' running values carry a
   tangent: two calls of one key, the tangent on the first total's running
   value, then on the second's, each give their own sums' tangents. *)
let test_seed_tangents () =
  Compiled.here ();
  let t1 = Rune.Total.make () and t2 = Rune.Total.make () in
  let g =
    Rune.jit' (fun c ->
        Rune.Total.add t1 (Nx.mul_s c 2.);
        Rune.Total.add t2 (Nx.mul_s c 3.);
        c)
  in
  let c = v64 [| 1.; 2. |] in
  let sums first x =
    let zero = Nx.zeros f64 [| 2 |] in
    let (_, s1), s2 =
      Rune.Total.collect t2 ~init:zero (fun () ->
          Rune.Total.collect t1 ~init:zero (fun () ->
              Rune.Total.add (if first then t1 else t2) x;
              g c))
    in
    Nx.stack [ s1; s2 ]
  in
  let x = v64 [| 5.; 7. |] and dx = v64 [| 1.; 1. |] in
  let tangent first = bits (snd (Rune.jvp' (sums first) x dx)) in
  let ones = Nx.ones f64 [| 2 |] and zeros = Nx.zeros f64 [| 2 |] in
  equal ~msg:"the first's" bits_t
    (bits (Nx.stack [ ones; zeros ]))
    (tangent true);
  equal ~msg:"the second's" bits_t
    (bits (Nx.stack [ zeros; ones ]))
    (tangent false)

(* Integer constants keep every bit of their width and wrap at it: each integer
   dtype's extremes as constants, added to its extremes. *)
let test_int_constants () =
  Compiled.here ();
  let case (Nx.Dtype.Any dt) =
    match Nx.Dtype.kind dt with
    | Signed | Unsigned ->
        let lo = Nx.Dtype.min_value dt and hi = Nx.Dtype.max_value dt in
        let x = Nx.create dt [| 3 |] [| lo; hi; Nx.Dtype.one dt |] in
        let f x =
          Nx.add (Nx.mul x (Nx.scalar dt hi)) (Nx.sub x (Nx.scalar dt lo))
        in
        let msg = Format.asprintf "%a" Nx.pp_dtype dt in
        [ ((msg, codes (f x)), Batch.call T.tensor x T.tensor f codes) ]
    | Float | Complex | Boolean -> []
  in
  let k = 0x7edc_ba98_7654_3211L in
  let x = Nx.create Nx.int64 [| 2 |] [| 0L; -1L |] in
  let f x = Nx.add x (Nx.scalar Nx.int64 k) in
  let wide =
    (("a 64-bit constant", codes (f x)), Batch.call T.tensor x T.tensor f codes)
  in
  let expected, calls =
    List.split (List.concat_map case Nx.Dtype.all @ [ wide ])
  in
  List.iter2
    (fun (msg, want) y -> equal ~msg codes_t want y)
    expected (Batch.run calls)

(* Errors *)

let test_errors () =
  Compiled.here ();
  let x = v [| 1.; 2. |] in
  let named name jit =
    let d = Nx.donate (v [| 1.; 2. |]) in
    ignore (jit Nx.neg d);
    Compiled.here ();
    raises
      ~msg:(name ^ ": a consumed argument")
      (Invalid_argument ("Nx.to_array: float32 [2] was donated to " ^ name))
      (fun () -> Nx.to_array d);
    raises ~msg:(name ^ ": a read")
      (Invalid_argument ("Nx.item: the value is traced by " ^ name))
      (fun () -> jit (fun y -> Nx.scalar f32 (Nx.item [ 0 ] y)) x)
  in
  named "Rune.jit" (fun f -> Rune.jit T.(tensor @-> returns tensor) f);
  named "Rune.jit'" Rune.jit'

(* Values of other interpretations

   A compiled function's program holds its own values and constants. A value of
   a live interpretation, around the call or applied by the function around a
   construct, is a capture, which the message names by its owner. A value that
   every operation refuses (one of an interpretation that has returned or of an
   inert one) is refused in nx's words: by the operation that reads it, by the
   construct given it, and under the compiled function's name where the function
   returns it. *)
type ('v, 's, 'd) Nx.Prim.payload +=
  | Stands_for : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.Prim.payload

(* [f w] inside an interpretation named [name] that is none of rune's, [w] a
   value it owns that stands for [x]: an operation on [w] is the operation on
   [x]. It answers no construct, as rune's interpretations do. *)
let standing ~name x f =
  let rule i ~by op =
    let read (type v s d) (y : (v, s, d) Nx.t) : (v, s, d) Nx.t =
      match Nx.Prim.payload i y with Some (Stands_for x) -> x | _ -> y
    in
    Nx.Prim.eval ~by (Nx.Prim.map read op)
  in
  Nx.Prim.interpret ~name Values rule (fun i ->
      f (Nx.Prim.traced i (Nx.Prim.form x) (Stands_for x)))

let owner_rows =
  let x = v [| 1.; 2. |] in
  let s = T.(tensor @-> returns tensor) in
  let sum w = Rune.jit' (fun z -> Nx.add z w) x in
  let captured ?(by = "Rune.jit'") who =
    Printf.sprintf
      "%s: the function captures a value %s traces; pass it as an argument" by
      who
  in
  let after by who =
    Printf.sprintf "%s: a value of %s, used after %s returned" by who who
  in
  (* A value of [Rune.grad'] that has returned, made inside the function. *)
  let leaked z =
    let cell = ref None in
    ignore
      (Rune.grad'
         (fun y ->
           cell := Some y;
           Nx.sum y)
         z);
    Option.get !cell
  in
  let refusal = "a stand-in of Test.inert, which only Test.reader reads" in
  let inert () =
    let i = Nx.Prim.inert ~name:"Test.inert" refusal in
    Nx.Prim.traced i (Nx.Prim.form x) (Stands_for x)
  in
  [
    ( "Rune.grad' around the call",
      captured "Rune.grad'",
      fun () -> ignore (Rune.grad' (fun w -> Nx.sum (sum w)) x) );
    ( "Rune.jvp' around the call",
      captured "Rune.jvp'",
      fun () -> ignore (Rune.jvp' sum x x) );
    ( "Rune.vmap' around the call",
      captured "Rune.vmap'",
      fun () -> ignore (Rune.vmap' (fun w -> Nx.sum (sum w)) x) );
    ( "Rune.scan' around the call",
      captured "Rune.scan'",
      fun () ->
        ignore (Rune.scan' (fun c row -> (sum c, row)) ~init:x (Nx.stack [ x ]))
    );
    ( "Rune.remat around the call",
      captured "Rune.remat",
      fun () -> ignore (Rune.remat s sum x) );
    ( "Rune.jit' around the call",
      captured "Rune.jit'",
      fun () -> ignore (Rune.jit' sum x) );
    ( "another interpretation around the call",
      captured "Test.around",
      fun () -> ignore (standing ~name:"Test.around" x sum) );
    ( "Rune.jit names itself",
      captured ~by:"Rune.jit" "Rune.grad'",
      fun () ->
        ignore
          (Rune.grad' (fun w -> Nx.sum (Rune.jit s (fun z -> Nx.add z w) x)) x)
    );
    ( "a capture of a construct",
      captured "Rune.grad'",
      fun () ->
        ignore
          (Rune.grad'
             (fun w ->
               Nx.sum
                 (Rune.jit' (fun z -> Rune.remat s (fun a -> Nx.add a w) z) x))
             x) );
    ( "a capture returned",
      captured "Rune.grad'",
      fun () ->
        ignore (Rune.grad' (fun w -> Nx.sum (Rune.jit' (fun _ -> w) x)) x) );
    ( "a live interpretation the function applies, whose value the trace reads \
       outside its extent, is named as an owner",
      captured "Test.adapted",
      fun () ->
        ignore
          (Rune.jit'
             (fun z ->
               standing ~name:"Test.adapted" z (fun w ->
                   Rune.remat s (fun a -> Nx.add a w) z))
             x) );
    ( "an operation on a value of a transformation that has returned",
      after "Nx.add" "Rune.grad'",
      fun () -> ignore (Rune.jit' (fun z -> Nx.add z (leaked z)) x) );
    ( "a construct given a value of a transformation that has returned",
      after "Rune.remat" "Rune.grad'",
      fun () -> ignore (Rune.jit' (fun z -> Rune.remat s Nx.neg (leaked z)) x)
    );
    ( "a result of a transformation that has returned",
      after "Rune.jit'" "Rune.grad'",
      fun () -> ignore (Rune.jit' leaked x) );
    ( "an operation on a value of an inert interpretation",
      "Nx.add: " ^ refusal,
      fun () ->
        let w = inert () in
        ignore (Rune.jit' (fun z -> Nx.add z w) x) );
    ( "a construct given a value of an inert interpretation",
      "Rune.remat: " ^ refusal,
      fun () ->
        let w = inert () in
        ignore (Rune.jit' (fun _ -> Rune.remat s Nx.neg w) x) );
    ( "a result of an inert interpretation",
      "Rune.jit': " ^ refusal,
      fun () ->
        let w = inert () in
        ignore (Rune.jit' (fun _ -> w) x) );
  ]

let test_owner (_, message, f) = raises (Invalid_argument message) f

(* An exception the function raises passes through a call with the backtrace of
   its raise, whose first slot is the raise's line. *)
let raised = ref 0

let raising x =
  raised := __LINE__ + 1;
  if Sys.opaque_identity true then raise Exit;
  x

let test_backtrace () =
  let jit = Rune.jit T.(tensor @-> returns tensor) raising in
  let at = raised_at Exit (fun () -> jit (v [| 1. |])) in
  equal ~msg:"the first slot" site_t (Some ("test_jit.ml", !raised)) at

(* Donation, as users step state *)

(* One handle at two leaves: the call reads it at both and consumes it. An
   array beside its own handle raises. *)
let test_two_leaves () =
  Compiled.here ();
  let f a b = Nx.sub a (Nx.flip b) in
  let xs = [| 1.; -0.; 2.5 |] in
  let x = fresh xs in
  equal ~msg:"kept" bits_t (bits (f x x)) (bits (Rune.jit (pair_fn ()) f x x));
  let d = fresh xs in
  let h = Nx.donate d in
  equal ~msg:"one handle at two leaves" bits_t
    (bits (f x x))
    (bits (Rune.jit (pair_fn ()) f h h));
  dead d;
  spent h;
  let d = fresh xs in
  invalid ~sub:"Rune.jit: float32 [3] was donated" (fun () ->
      Rune.jit (pair_fn ()) f (Nx.donate d) d)

(* A donated leaf returned unchanged beside one computed from another. *)
let test_returned_leaf () =
  Compiled.here ();
  let state = T.(pair tensor tensor) in
  let g = Rune.jit T.(state @-> returns state) (fun (a, b) -> (a, Nx.neg b)) in
  let a = fresh [| 1.; -0. |] and b = fresh [| 2.; 3. |] in
  let ra, rb = g (Nx.donate a, Nx.donate b) in
  equal bits_t (bits (fresh [| 1.; -0. |])) (bits ra);
  equal bits_t (bits (fresh [| -2.; -3. |])) (bits rb);
  dead a;
  dead b

(* A value one compiled function captures and another call donates: the first
   program reads it as traced, and the donor lends nothing. *)
let test_captured_donor () =
  Compiled.here ();
  let c = fresh [| 1.; 2. |] in
  let g = Rune.jit' (fun x -> Nx.add x c) in
  let x = fresh [| 10.; -0. |] in
  ignore (g x);
  let y = Rune.jit' Nx.neg (Nx.donate c) in
  equal ~msg:"the donating call" bits_t (bits (fresh [| -1.; -2. |])) (bits y);
  equal ~msg:"the capturing call" bits_t
    (bits (fresh [| 11.; 2. |]))
    (bits (g x))

(* Associative scans over tuples *)

(* A 2 x 2 int32 matrix as four arrays, [b · a] wrapping: exact, so every order
   of the combinations gives the same bits. *)
let product ((a00, a01), (a10, a11)) ((b00, b01), (b10, b11)) =
  let open Nx in
  ( (add (mul b00 a00) (mul b01 a10), add (mul b00 a01) (mul b01 a11)),
    (add (mul b10 a00) (mul b11 a10), add (mul b10 a01) (mul b11 a11)) )

let two_pairs = T.(pair (pair tensor tensor) (pair tensor tensor))

(* The extents a circuit treats apart: none, one, a power of two, one either
   side of it, and past 64. *)
let extent =
  let open Gen in
  frequency
    [
      (1, constant 0);
      (1, constant 1);
      (1, map (fun k -> 1 lsl k) (int_range 1 6));
      (1, map (fun k -> (1 lsl k) + 1) (int_range 1 6));
      (1, map (fun k -> (1 lsl k) - 1) (int_range 2 6));
      (1, int_range 65 130);
    ]

(* The matrices' four arrays computed from one, two or four operands: tolk
   inlines a value that reads at most three buffers into each of its readers. *)
type scan_case = Scan_case of int array * int * Operand.t array

let scan_cases =
  let open Gen in
  (let* n = extent in
   let* s, axis = of_list [ ([| n |], 0); ([| n; 2 |], 0); ([| 2; n |], -1) ] in
   let* k = of_list [ 1; 2; 4 ] in
   let+ xs = array ~size:(constant k) (draw s) in
   Scan_case (s, axis, xs))
  |> with_pp (fun ppf (Scan_case (s, axis, xs)) ->
      Format.fprintf ppf "%a along %d, views %a" pp_shape s axis
        (Format.pp_print_list ~pp_sep:Format.pp_print_space pp_view)
        (Array.to_list (Array.map (fun (o : Operand.t) -> o.view) xs)))

(* Cases that reach every cover, so that each run meets them whatever the seed
   draws: no element and one operand; one element; a power of two over two
   operands; an odd extent past 64 over four, three of them views. *)
let scan_examples =
  let o view n =
    { view; values = Array.init n (fun i -> F (Float.of_int ((i mod 5) - 2))) }
  in
  [
    Scan_case ([| 0 |], 0, [| o Plain 0 |]);
    Scan_case ([| 1; 2 |], 0, [| o Flipped 2 |]);
    Scan_case ([| 8 |], 0, [| o Plain 8; o Strided 16 |]);
    Scan_case
      ( [| 2; 65 |],
        -1,
        [| o Plain 130; o Permuted 130; o Broadcast 65; o (Offset 1) 131 |] );
  ]

let scan (Scan_case (s, axis, xs)) =
  let n = s.(if axis < 0 then Array.length s + axis else axis) in
  cover "no element" (n = 0);
  cover "one element" (n = 1);
  cover "a power of two past 1" (n > 1 && n land (n - 1) = 0);
  cover "an odd extent past 1" (n > 1 && n mod 2 = 1);
  cover "past 64 elements" (n > 64);
  cover "one operand" (Array.length xs = 1);
  cover "four operands" (Array.length xs = 4);
  cover "a view operand"
    (Array.exists (fun (o : Operand.t) -> o.view <> Plain) xs);
  let m = Array.map (make Nx.int32 s) xs in
  let k = Array.length m in
  let x = ((m.(0), m.(1 mod k)), (m.(2 mod k), m.(3 mod k))) in
  let f ((a, b), (c, d)) =
    let x = ((a, Nx.add_s b 1l), (Nx.add_s c 2l, Nx.add_s d 3l)) in
    Nx.associative_scan ~axis two_pairs product x
  in
  let leaves ((a, b), (c, d)) = List.map codes [ a; b; c; d ] in
  let eager = outcome (fun () -> leaves (f x)) in
  Batch.check ~alone:(refused eager) (Batch.call two_pairs x two_pairs f leaves)
    (fun y -> equal (outcome_t (Testable.list codes_t)) eager (outcome y))

(* A case draws four scans, which compile to one program. *)
let law_scan cs =
  Compiled.here ();
  Batch.checks (List.map scan cs)

(* Values computed again

   A value of [k] steps of [y * y + y] from [x], int32 wrapping, read at two
   indices, by a running sum's windows, by sums over its rows in blocks of 4
   rows, or by a product of 16 rows by it: the compiler stores it or computes it
   again in each reader, as its work decides, and either gives eager's bits. *)

let rec steps k x = if k = 0 then x else steps (k - 1) Nx.(add (mul x x) x)

let recomputed_cases =
  Gen.(
    pair
      (of_list [ `Twice; `Windows; `Blocked; `Dense ])
      (frequency
         [
           (1, int_range 0 19); (1, int_range 20 200); (1, int_range 201 300);
         ]))
  |> Gen.with_pp (fun ppf (how, k) ->
      Format.fprintf ppf "%d steps %s" k
        (match how with
        | `Twice -> "read twice"
        | `Windows -> "in a running sum"
        | `Blocked -> "summed in blocks of rows"
        | `Dense -> "in a product of rows"))

let recomputed (how, k) =
  cover "read twice" (how = `Twice);
  cover "in a running sum" (how = `Windows);
  cover "summed in blocks of rows" (how = `Blocked);
  cover "in a product of rows" (how = `Dense);
  cover "a few steps" (k < 20);
  cover "hundreds of steps" (k > 200);
  let x =
    Nx.create Nx.int32 [| 4; 16 |]
      (Array.init 64 (fun i -> Int32.of_int ((i * 7919) - 250)))
  in
  let rows =
    Nx.create Nx.int32 [| 16; 16 |]
      (Array.init 256 (fun i -> Int32.of_int ((i * 104729) - 9000)))
  in
  let f x =
    let y = steps k x in
    match how with
    | `Twice -> Nx.add y (Nx.flip ~axes:[ 1 ] y)
    | `Windows -> Nx.cumsum ~axis:1 y
    | `Blocked ->
        let blocks =
          Nx.reshape [| 16; 16 |]
            (Nx.broadcast_to [| 4; 4; 16 |] (Nx.reshape [| 4; 1; 16 |] y))
        in
        Nx.sum ~axes:[ 1 ] (Nx.mul blocks rows)
    | `Dense ->
        let merged t =
          Nx.reshape [| 64; 16 |] (Nx.broadcast_to [| 16; 4; 16 |] t)
        in
        Nx.sum ~axes:[ 1 ]
          (Nx.mul
             (merged (Nx.reshape [| 16; 1; 16 |] rows))
             (merged (Nx.reshape [| 1; 4; 16 |] y)))
  in
  let eager = outcome (fun () -> codes (f x)) in
  checking codes_t eager T.tensor x codes f

(* A case draws four values, whose functions compile to one program. *)
let law_recomputed cs =
  Compiled.here ();
  Batch.checks (List.map recomputed cs)

(* Numberings

   Nx.unique with a size: eager, nx.cpu's table; compiled, rune's composition
   of sorts and scatters. Keys of int32 from three values, or float64 NaNs of
   either sign and zeros of either sign, as elements or rows. *)

type unique_case =
  | Unique_case : ('v, 's) Nx.dtype * int array * 'v array * int -> unique_case

let unique_cases =
  let open Gen in
  (let* rows = bool in
   let* n = int_range 0 9 in
   let* w = int_range 0 3 in
   let s = if rows then [| n; w |] else [| n |] in
   let size = Array.fold_left ( * ) 1 s in
   let* m = int_range 0 (n + 2) in
   let* floats = bool in
   if floats then
     let floats = of_list [ nan; -.nan; 0.; -0.; 1. ] in
     let+ vs = array ~size:(constant size) floats in
     Unique_case (f64, s, vs, m)
   else
     let+ vs = array ~size:(constant size) (map Int32.of_int (int_range 0 2)) in
     Unique_case (Nx.int32, s, vs, m))
  |> with_pp (fun ppf (Unique_case (dt, s, _, m)) ->
      Format.fprintf ppf "%a %a size %d" Nx.pp_dtype dt pp_shape s m)

let unique (Unique_case (dt, s, vs, m)) =
  cover "rows" (Array.length s = 2);
  cover "first and counts cut" (m < s.(0));
  let x = Nx.create dt s vs in
  let f x =
    let g = Nx.unique ~size:m x in
    Nx.concatenate ~axis:0
      [ g.ids; g.first; g.counts; Nx.reshape [| 1 |] g.count ]
  in
  checking codes_t (outcome (fun () -> codes (f x))) T.tensor x codes f

(* A case draws four numberings, which compile to one program. *)
let law_unique cs =
  Compiled.here ();
  Batch.checks (List.map unique cs)

(* Lane searches

   Nx.searchsorted_along_axis: lanes along either axis of a 2-d value, of
   float64 NaNs and zeros of either sign, infinities and ones, or of int32 from
   three values, in order or not. The other axis has one extent in both
   values, or extent 1 in one of them. *)

type lanes_case =
  | Lanes_case :
      ('v, 's) Nx.dtype * int * int array * 'v array * int array * 'v array
      * bool
      -> lanes_case

let lanes_cases =
  let open Gen in
  (let* axis = int_range (-2) 1 in
   let a = (axis + 2) mod 2 in
   let* m = int_range 0 5 in
   let* k = int_range 0 3 in
   let* e = int_range 0 3 in
   let* one = int_range 0 2 in
   let shape lane o =
     Array.init 2 (fun i -> if i = a then lane else if one = o then 1 else e)
   in
   let s = shape m 1 and t = shape k 2 in
   let n s = Array.fold_left ( * ) 1 s in
   let* sorted = bool in
   let* floats = bool in
   if floats then
     let fs = of_list [ nan; -.nan; 0.; -0.; 1.; infinity; neg_infinity ] in
     let* vs = array ~size:(constant (n s)) fs in
     let+ ws = array ~size:(constant (n t)) fs in
     Lanes_case (f64, axis, s, vs, t, ws, sorted)
   else
     let is = map Int32.of_int (int_range 0 2) in
     let* vs = array ~size:(constant (n s)) is in
     let+ ws = array ~size:(constant (n t)) is in
     Lanes_case (Nx.int32, axis, s, vs, t, ws, sorted))
  |> with_pp (fun ppf (Lanes_case (dt, axis, s, _, t, _, sorted)) ->
      Format.fprintf ppf "%a %a in %a axis %d%s" Nx.pp_dtype dt pp_shape t
        pp_shape s axis
        (if sorted then "" else " unsorted"))

let lanes_check (Lanes_case (dt, axis, s, vs, t, ws, sorted)) =
  let a = (axis + 2) mod 2 in
  let lanes = if s.(1 - a) = 1 then t.(1 - a) else s.(1 - a) in
  let sought = lanes * t.(a) > 0 in
  let nan (type v s) (dt : (v, s) Nx.dtype) (xs : v array) =
    match Nx.Dtype.kind dt with
    | Float -> Array.exists Float.is_nan xs
    | _ -> false
  in
  cover "a search" sought;
  cover "a NaN key" (sought && (nan dt vs || nan dt ws));
  cover "a broadcast lane" (sought && s.(1 - a) <> t.(1 - a));
  cover "unsorted lanes" (sought && (not sorted) && s.(a) > 1);
  let x = Nx.create dt s vs in
  let x = if sorted then fst (Nx.sort ~axis x) else x in
  let v = Nx.create dt t ws in
  let f (x, v) =
    let search side = Nx.searchsorted_along_axis ~axis ~side x v in
    Nx.stack [ search `Left; search `Right ]
  in
  checking codes_t
    (Value (codes (f (x, v))))
    T.(pair tensor tensor)
    (x, v) codes f

(* A case draws eight searches, which compile to one program. *)
let law_lanes cs =
  Compiled.here ();
  Batch.checks (List.map lanes_check cs)

(* Packed views

   A uint4 sort along the last axis of a [2; 3] view of a [3; 5] uint4 of
   distinct elements, every other row and column, flipped: its kernel is 3 rows
   by the 2 nibbles of a byte, read at clamped indices. Clang 18 crashed on old
   rune's clamps for a processor with AVX-512: its vectorizer turned them into
   invalid code. *)

let strided_sorts =
  let pp = Format.(pp_print_list ~pp_sep:pp_print_space pp_print_int) in
  Gen.with_pp pp
    (Gen.map
       (List.filteri (fun i _ -> i < 15))
       (Gen.permutation (List.init 16 Fun.id)))

let law_strided_sort xs =
  Compiled.here ();
  let every_other axis t =
    Nx.squeeze ~axes:[ -1 ] (Nx.sliding_window ~axis ~window:1 ~step:2 t)
  in
  let a = Nx.create Nx.uint4 [| 3; 5 |] (Array.of_list xs) in
  let a = Nx.flip (every_other (-1) (every_other 0 a)) in
  let sort a = fst (Nx.sort a) in
  equal (outcome_t codes_t)
    (outcome (fun () -> codes (sort a)))
    (compiled (fun () -> codes (Rune.jit' sort a)))

(* Segmented contractions

   Elements are multiples of [1/2] up to [2] in magnitude, which every float
   dtype holds, so that every partial sum of a contraction of up to 140 terms
   is exact in its float32 or float64 accumulator: a compiled result and
   eager's then round one exact value, and agree but for a zero's sign, which
   a segmented contraction leaves open. A [Rows] contraction multiplies x[n;
   k] by W[g; j; k], a [Contracting] one x[n; k] by y[n; j] into [g; k; j],
   their [n] indices grouped by ids that may fall outside the groups, as
   {!Nx_kernel.type-segments} allows: [Rows] of a row a group or more, whose
   slices of [j k], [j] of 4 or 5, hold as many elements as there are
   groups, is computed in blocks, of 64 rows from 16 rows a group, and a
   pair of 24 indices or more in 3 or 4 groups in blocks. *)

type segmented = {
  sdt : Nx.Dtype.any;
  rows : bool;
  n : int;
  k : int;
  j : int;
  g : int;
  ids : int64 array;
  xs : float array;
  ws : float array;
}

let segmented_dts =
  Nx.Dtype.
    [
      Any Nx.float64;
      Any Nx.float32;
      Any Nx.float16;
      Any Nx.bfloat16;
      Any Nx.float8_e4m3fn;
      Any Nx.float8_e5m2;
      Any Nx.float4_e2m1fn;
    ]

(* Ids of [n] indices in [g] groups: drawn around the groups, int64's
   extremes included; all of one group; or the first [b] of group [0], [b]
   a block's 64 rows or past it, the others drawn. *)
let segment_ids mode ~n ~g =
  let open Gen in
  let entry =
    frequency
      [
        (8, map Int64.of_int (int_range (-1) g));
        (1, of_list [ Int64.min_int; Int64.max_int ]);
      ]
  in
  let+ ids = array ~size:(constant n) entry in
  match mode with
  | `Drawn -> ids
  | `One -> Array.make n 0L
  | `Block b ->
      Array.mapi
        (fun r id -> if r < b then 0L else if id = 0L then 1L else id)
        ids

let segmented_cases ?(dts = segmented_dts) () =
  let open Gen in
  let half = map (fun i -> Float.of_int i /. 2.) (int_range (-4) 4) in
  let elements n = array ~size:(constant n) half in
  let* sdt = of_list dts and+ rows = bool in
  let* mode =
    frequency
      [
        (3, constant `Drawn);
        (1, constant `One);
        (3, constant (`Block 64));
        (3, map (fun b -> `Block b) (int_range 65 100));
      ]
  in
  let* n =
    match mode with
    | `Block b -> int_range b 140
    | `Drawn | `One ->
        frequency
          [ (1, int_range 0 3); (3, int_range 24 40); (2, int_range 60 140) ]
  in
  let* g = frequency [ (1, constant 1); (3, int_range 2 4) ] in
  let* k = int_range 1 3 and+ j = int_range 4 5 in
  let* ids = segment_ids mode ~n ~g in
  let* xs = elements (n * k) in
  let+ ws = elements (if rows then g * j * k else n * j) in
  { sdt; rows; n; k; j; g; ids; xs; ws }

let pp_segmented ppf c =
  let (Nx.Dtype.Any d) = c.sdt in
  Format.fprintf ppf "%a %s n %d k %d j %d g %d ids [%s]" Nx.pp_dtype d
    (if c.rows then "rows" else "contracting")
    c.n c.k c.j c.g
    (String.concat "; " (Array.to_list (Array.map Int64.to_string c.ids)))

let segmented_cases ?dts () =
  Gen.with_pp pp_segmented (segmented_cases ?dts ())

(* A pair of 30 indices in blocks, its group [1] empty and two indices in
   none; 70 rows of one group, in blocks, its count past a block's; 64 rows
   of a group, a block exactly, and 6 of another; and no index. *)
let segmented_examples dt =
  let half n = Array.init n (fun i -> Float.of_int ((i mod 7) - 3) /. 2.) in
  let blocked =
    {
      sdt = dt;
      rows = false;
      n = 30;
      k = 2;
      j = 3;
      g = 3;
      ids =
        Array.init 30 (fun r ->
            if r < 2 then -1L else if r mod 2 = 0 then 2L else 0L);
      xs = half 60;
      ws = half 90;
    }
  in
  let one =
    {
      blocked with
      rows = true;
      n = 70;
      g = 1;
      ids = Array.make 70 0L;
      xs = half 140;
      ws = half 6;
    }
  in
  let block =
    {
      one with
      g = 2;
      ids = Array.init 70 (fun r -> if r < 64 then 0L else 1L);
      ws = half 12;
    }
  in
  [ blocked; one; block; { one with n = 0; ids = [||]; xs = [||] } ]

(* The group of each index, by {!Nx_kernel.type-segments}' rule. *)
let group_of c r =
  let id = c.ids.(r) in
  if id >= 0L && id < Int64.of_int c.g then Some (Int64.to_int id) else None

let cover_segmented c =
  let counts = Array.make c.g 0 in
  let add e = counts.(e) <- counts.(e) + 1 in
  List.iter (fun r -> Option.iter add (group_of c r)) (List.init c.n Fun.id);
  let held = Array.fold_left ( + ) 0 counts in
  cover "rows" c.rows;
  cover "rows in blocks" (c.rows && c.n >= c.g);
  cover "a group past a block's rows" (Array.exists (fun k -> k > 64) counts);
  cover "a group of a block's rows exactly" (Array.exists (( = ) 64) counts);
  cover "a contracting pair in blocks" ((not c.rows) && c.n >= 24 && c.g >= 3);
  cover "one group" (c.g = 1);
  cover "an empty group" (Array.exists (( = ) 0) counts);
  cover "an index in no group" (held < c.n);
  cover "no index" (c.n = 0)

(* [segmented_of c] is the contraction of [c] on [x], [w] and the ids. *)
let segmented_of (type s d) c (x : (float, s, d) Nx.t) w ids =
  let segments : _ Nx_kernel.segments =
    if c.rows then Rows { ids; a_axis = 0; b_axis = 0 }
    else Contracting { ids; groups = c.g; pair = 0 }
  in
  let acc : Nx.Dtype.any =
    match Nx.dtype x with
    | Nx.Dtype.Float64 -> Any Nx.float64
    | Float32 | Float16 | Bfloat16 | Float8_e4m3fn | Float8_e5m2
    | Float4_e2m1fn ->
        Any f32
  in
  Nx.Prim.eval ~by:"test"
    (Contract
       {
         batch = Iarray.of_list [];
         contracting =
           Iarray.of_list (if c.rows then [ (1, 2) ] else [ (0, 0) ]);
         acc;
         out = Nx.dtype x;
         a = x;
         b = w;
         init = None;
         a_scale = None;
         b_scale = None;
         segments = Some segments;
         sum = false;
       })

let operands (type s) (dt : (float, s) Nx.dtype) c =
  let x = Nx.create dt [| c.n; c.k |] c.xs in
  let ws = if c.rows then [| c.g; c.j; c.k |] else [| c.n; c.j |] in
  let w = Nx.create dt ws c.ws in
  (x, w, Nx.create Nx.int64 [| c.n |] c.ids)

(* [x]'s values as float64, zeros as [+0]. *)
let as_floats x =
  Array.map (fun v -> if v = 0. then 0. else v) (Nx.to_array (Nx.cast f64 x))

let same msg u v = equal ~msg (array float_exact) (as_floats u) (as_floats v)

(* [jitted f] is [f ()], which must compile every call it makes. *)
let jitted f =
  match compiled f with Value v -> v | Raised e -> fail ("raised " ^ e)

(* [c]'s exact result, group by group, rounded once into [dt]. *)
let segmented_reference (type s) (dt : (float, s) Nx.dtype) c =
  let x r q = c.xs.((r * c.k) + q) in
  let shape, value =
    if c.rows then
      ( [| c.n; c.j |],
        fun i ->
          let r = i.(0) and jq = i.(1) in
          match group_of c r with
          | None -> 0.
          | Some e ->
              let s = ref 0. in
              for q = 0 to c.k - 1 do
                s := !s +. (x r q *. c.ws.((((e * c.j) + jq) * c.k) + q))
              done;
              !s )
    else
      ( [| c.g; c.k; c.j |],
        fun i ->
          let e = i.(0) and q = i.(1) and jq = i.(2) in
          let s = ref 0. in
          for r = 0 to c.n - 1 do
            if group_of c r = Some e then
              s := !s +. (x r q *. c.ws.((r * c.j) + jq))
          done;
          !s )
  in
  Nx.cast dt (Nx.init f64 shape value)

let segmented_call c =
  let (Nx.Dtype.Any dt) = c.sdt in
  match Nx.Dtype.kind dt with
  | Float ->
      let x, w, o = operands dt c in
      Batch.call
        T.(triple tensor tensor tensor)
        (x, w, o) T.tensor
        (fun (x, w, o) -> segmented_of c x w o)
        as_floats
  | _ -> assert false

let check_segmented c compiled =
  cover_segmented c;
  let (Nx.Dtype.Any dt) = c.sdt in
  match Nx.Dtype.kind dt with
  | Float ->
      let x, w, o = operands dt c in
      let eager = segmented_of c x w o in
      same "eager" (segmented_reference dt c) eager;
      equal ~msg:"jit" (array float_exact) (as_floats eager) (compiled ())
  | _ -> assert false

let segmented_f32_examples = segmented_examples (Nx.Dtype.Any f32)

(* A case's contractions compile to one program. *)
let law_segmented = Batch.each segmented_call check_segmented

(* The gradients of [<c, y>], [c] of [y]'s shape, by both operands: jit of grad
   and grad of jit give eager's. A case's contractions compile to one program
   each way: the compiled losses are summed, whose gradient by each case's
   operands is that case's loss's. *)
let law_segmented_grad cs =
  Compiled.here ();
  let both = T.(pair tensor tensor) in
  let prepare c =
    cover_segmented c;
    let x, w, o = operands f64 c in
    let y = segmented_of c x w o in
    let ct =
      Nx.create f64 (Nx.shape y)
        (Array.init (Nx.numel y) (fun i -> Float.of_int ((i mod 5) - 2) /. 2.))
    in
    let loss (x, w) = Nx.sum (Nx.mul ct (segmented_of c x w o)) in
    ((x, w), loss, Rune.grad both loss (x, w))
  in
  let cases = List.map prepare cs in
  let args = List.map (fun (xw, _, _) -> xw) cases in
  let losses xws = List.map2 (fun (_, loss, _) xw -> loss xw) cases xws in
  let grads xws =
    List.map2 (fun (_, loss, _) xw -> Rune.grad both loss xw) cases xws
  in
  let jit_grads =
    jitted (fun () -> Rune.jit T.(list both @-> returns (list both)) grads args)
  in
  let compiled = Rune.jit T.(list both @-> returns (list tensor)) losses in
  let total xws = List.fold_left Nx.add (Nx.scalar f64 0.) (compiled xws) in
  let grad_jits = jitted (fun () -> Rune.grad T.(list both) total args) in
  List.iteri
    (fun i ((_, _, (gx, gw)), ((gx', gw'), (hx, hw))) ->
      let same what = same (Printf.sprintf "case %d, %s" i what) in
      same "jit of grad, x" gx gx';
      same "jit of grad, w" gw gw';
      same "grad of jit, x" gx hx;
      same "grad of jit, w" gw hw)
    (List.combine cases (List.combine jit_grads grad_jits))

(* A group's weight gradient

   The weight gradient of a [Rows] product of [x[n; k]] by [w[g; j; k]] is a
   [Contracting] contraction: group [e]'s slice is the sum of [ct_r ⊗ x_r] over
   its rows [r] alone, in their order. Its bits are a function of the shapes
   and of the group's own rows ({!Nx_kernel.section-contraction}), so they
   stay whatever the other groups hold and wherever the group's rows lie. Two
   layouts keep group [target]'s rows, in order, and draw apart their
   positions and the other indices' ids. *)

type group_grad = {
  gn : int;
  gg : int;
  gk : int;
  gj : int;
  target : int;
  m : int;
  layouts : (int * int * int64 array) * (int * int * int64 array);
  rows : float array;
}

let pp_group_grad ppf c =
  let (sa, da, _), (sb, db, _) = c.layouts in
  Format.fprintf ppf
    "n %d g %d k %d j %d, group %d of %d rows; from %d by %d; from %d by %d"
    c.gn c.gg c.gk c.gj c.target c.m sa da sb db

(* A [float32] of wide magnitude, so that a sum's association shows in its
   bits. *)
let wide_value =
  let open Gen in
  let+ m = int_range 0x800000 0xffffff
  and+ e = int_range (-36) (-12)
  and+ neg = bool in
  let v = Float.ldexp (Float.of_int m) e in
  if neg then -.v else v

(* The block sizes below [n] that a [Contracting] lowering of [n] indices in
   [g] groups chooses between (Rune.Lower_reduce.contract), which draws reach
   counts near. *)
let block_sizes n g =
  if n <= g then []
  else
    let root = Float.to_int (Float.ceil (Float.sqrt (Float.of_int (n - g)))) in
    [ (n + g - 1) / g; max 1 root ]

(* Shapes of many indices a group, which blocks pay for, and of few. *)
let blocked_shapes = [ (128, 8, 3, 2); (2048, 32, 4, 4) ]

(* Shapes of more indices than groups that blocks don't pay for: no block size
   takes fewer products and sums than [g n], so each group takes one block of
   [n] indices. *)
let one_block_shapes = [ (64, 1, 2, 2); (12, 2, 3, 2) ]

let group_shapes =
  List.map (fun s -> (3, s)) blocked_shapes
  @ List.map
      (fun s -> (1, s))
      ([ (256, 256, 2, 2); (96, 128, 2, 2) ] @ one_block_shapes)

(* A layout: group [target]'s [m] rows from [start], [step] apart, and the
   other indices' ids drawn among the other groups and none. *)
let group_grads =
  let open Gen in
  let* gn, gg, gk, gj =
    frequency (List.map (fun (w, s) -> (w, constant s)) group_shapes)
  in
  let sizes = match block_sizes gn gg with [] -> [ gn ] | s -> s in
  let near =
    let* s = of_list sizes and+ q = int_range 1 3 and+ d = int_range (-1) 1 in
    constant (min gn (max 0 ((q * s) + d)))
  in
  let several = int_range (gn / 4) (gn / 2) in
  let* target = int_range 0 (gg - 1) in
  let* m =
    frequency
      [
        (3, constant 0);
        (3, constant 1);
        (4, near);
        (4, several);
        (4, int_range (gn - 1) gn);
      ]
  in
  let other =
    let+ id = int_range (-1) (gg - 1) in
    Int64.of_int (if id = target then gg else id)
  in
  let layout =
    let* step = int_range 1 3 in
    let step = if m * step > gn then 1 else step in
    let* start = int_range 0 (gn - (max 1 m * step) + step - 1) in
    let+ ids = array ~size:(constant gn) other in
    let ids = Array.copy ids in
    for i = 0 to m - 1 do
      ids.(start + (i * step)) <- Int64.of_int target
    done;
    (start, step, ids)
  in
  let* a = layout and+ b = layout in
  let+ rows = array ~size:(constant (m * (gk + gj))) wide_value in
  { gn; gg; gk; gj; target; m; layouts = (a, b); rows }

let group_grads = Gen.with_pp pp_group_grad group_grads

(* [w]'s gradient of [<ct, y>] for [y] the [Rows] product of [x] and [w]. *)
let rows_weight_grad x ct w ids =
  let rows w =
    Nx.Prim.eval ~by:"test"
      (Contract
         {
           batch = Iarray.of_list [];
           contracting = Iarray.of_list [ (1, 2) ];
           acc = Any f32;
           out = f32;
           a = x;
           b = w;
           init = None;
           a_scale = None;
           b_scale = None;
           segments = Some (Rows { ids; a_axis = 0; b_axis = 0 });
           sum = false;
         })
  in
  Rune.grad' (fun w -> Nx.sum (Nx.mul ct (rows w))) w

let jit_rows_weight_grad =
  Rune.jit
    T.(tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
    rows_weight_grad

(* A layout's [x], [ct] and ids: group [target]'s [i]th row holds [c.rows]'s
   [i]th, its [x] then its [ct], and the others a value of their index. *)
let group_operands c (start, step, ids) =
  let value at i =
    let r = i.(0) and q = at + i.(1) in
    let d = r - start in
    if d >= 0 && d mod step = 0 && d / step < c.m then
      c.rows.(((d / step) * (c.gk + c.gj)) + q)
    else Float.of_int ((((r * 7) + q) mod 11) - 5) /. 4.
  in
  let x = Nx.init f32 [| c.gn; c.gk |] (value 0) in
  let ct = Nx.init f32 [| c.gn; c.gj |] (value c.gk) in
  (x, ct, Nx.create Nx.int64 [| c.gn |] ids)

let law_group_grad c =
  Compiled.here ();
  let (sa, da, ia), (sb, db, ib) = c.layouts in
  let m = c.m in
  let sizes = block_sizes c.gn c.gg in
  let count ids e =
    Array.fold_left (fun k x -> if x = e then k + 1 else k) 0 ids
  in
  let others ids =
    List.init c.gg (fun e ->
        if e = c.target then -1 else count ids (Int64.of_int e))
  in
  cover "an empty group" (m = 0);
  cover "a group of one row" (m = 1);
  cover "a group of a block size's multiple, or one off it"
    (m > 1 && List.exists (fun s -> List.mem (m mod s) [ 0; 1; s - 1 ]) sizes);
  cover "a group of several blocks"
    (sizes <> [] && List.for_all (fun s -> m > 2 * s) sizes);
  cover "a group taking every block place"
    (List.mem (c.gn, c.gg, c.gk, c.gj) blocked_shapes
    && List.for_all (fun s -> (m + s - 1) / s = (c.gn + s - 1) / s) sizes);
  cover "fewer than two indices a group" (c.gn < 2 * c.gg);
  cover "more indices than groups, one block a group"
    (List.mem (c.gn, c.gg, c.gk, c.gj) one_block_shapes);
  cover "the group's rows moved" (sa <> sb || da <> db);
  cover "the group's rows apart" (m > 1 && (da > 1 || db > 1));
  cover "the other groups' counts differ" (others ia <> others ib);
  let la, lb = c.layouts in
  let w = Nx.zeros f32 [| c.gg; c.gj; c.gk |] in
  let slice layout =
    let x, ct, o = group_operands c layout in
    let dw = jitted (fun () -> jit_rows_weight_grad x ct w o) in
    Nx.slice [ Nx.I c.target ] dw
  in
  let a = slice la in
  equal ~msg:"the group's bits" bits_t (bits a) (bits (slice lb));
  (* Within [Nx.contract]'s bound of the group's [float64] sum, the rounding
     into [float32] included. *)
  let u = Float.ldexp 1. (-24) in
  let gamma k =
    let k = Float.of_int k in
    2. *. k *. u /. (1. -. (2. *. k *. u))
  in
  let row r q = c.rows.((r * (c.gk + c.gj)) + q) in
  let got = Nx.to_array a in
  for jq = 0 to c.gj - 1 do
    for kq = 0 to c.gk - 1 do
      let exact = ref 0. and size = ref 0. in
      for r = 0 to m - 1 do
        let p = row r (c.gk + jq) *. row r kq in
        exact := !exact +. p;
        size := !size +. Float.abs p
      done;
      let err = Float.abs (got.((jq * c.gk) + kq) -. !exact) in
      at_most
        ~msg:(Printf.sprintf "output [%d; %d]'s error" jq kq)
        float_exact ~than:(gamma (m + 2) *. !size) err
    done
  done

(* Experts: an MXFP4 stack of [e] experts of [n] outputs over 32 inputs,
   scale byte 127, applied to [t] tokens of [top] ids each, drawn from [-1]
   to [e], so that some fall outside the experts. Values are exact in each
   sum as above. A float64 [x] decodes the experts its ids name. *)

type experts = {
  xdt : Nx.Dtype.any;
  e : int;
  outs : int;
  t : int;
  top : int;
  ids : int array;
  codes : int array;
  inputs : float array;
}

let experts_cases =
  let open Gen in
  let* xdt =
    of_list Nx.Dtype.[ Any f32; Any Nx.float16; Any Nx.bfloat16; Any f64 ]
  in
  let* e = of_list [ 1; 3; 4 ] and+ outs = int_range 1 3 in
  let* t = of_list [ 0; 1; 6 ] and+ top = int_range 1 2 in
  let* ids = array ~size:(constant (t * top)) (int_range (-1) e) in
  let* codes = array ~size:(constant (e * outs * 16)) (int_range 0 255) in
  let half = map (fun i -> Float.of_int i /. 2.) (int_range (-4) 4) in
  let+ inputs = array ~size:(constant (t * 32)) half in
  { xdt; e; outs; t; top; ids; codes; inputs }

let experts_cases =
  experts_cases
  |> Gen.with_pp (fun ppf c ->
      let (Nx.Dtype.Any d) = c.xdt in
      Format.fprintf ppf "%a e %d n %d tokens %d top %d ids [%s]" Nx.pp_dtype
        d c.e c.outs c.t c.top
        (String.concat "; " (Array.to_list (Array.map string_of_int c.ids))))

(* One expert and no token; one expert, a token's second id past it; three
   experts, two named by none, an id below them. *)
let experts_examples =
  let halves n = Array.init n (fun i -> Float.of_int ((i mod 9) - 4) /. 2.) in
  let codes e = Array.init (e * 2 * 16) (fun i -> (i * 37) mod 256) in
  let base =
    {
      xdt = Nx.Dtype.Any f32;
      e = 1;
      outs = 2;
      t = 0;
      top = 1;
      ids = [||];
      codes = codes 1;
      inputs = [||];
    }
  in
  [
    base;
    { base with t = 1; top = 2; ids = [| 0; 1 |]; inputs = halves 32 };
    {
      base with
      e = 3;
      t = 1;
      top = 2;
      ids = [| -1; 2 |];
      codes = codes 3;
      inputs = halves 32;
    };
  ]

let experts c =
  let out = Array.exists (fun i -> i < 0 || i >= c.e) c.ids in
  cover "an id outside the experts" out;
  cover "one expert" (c.e = 1);
  cover "an expert no id names"
    (List.exists (fun x -> not (Array.mem x c.ids)) (List.init c.e Fun.id));
  cover "no token" (c.t = 0);
  let (Nx.Dtype.Any dt) = c.xdt in
  match Nx.Dtype.kind dt with
  | Float ->
      let codes = Nx.create Nx.uint8 [| c.e; c.outs; 16 |] c.codes in
      let scales = Nx.full Nx.uint8 [| c.e; c.outs; 1 |] 127 in
      let w = Nx_quant.mxfp4 ~scales codes in
      let ids =
        Nx.create Nx.int64 [| c.t; c.top |] (Array.map Int64.of_int c.ids)
      in
      let x = Nx.create dt [| c.t; 1; 32 |] c.inputs in
      let f (ids, x) = Nx_quant.apply_experts ~ids w x in
      let eager = as_floats (f (ids, x)) in
      Batch.check
        (Batch.call T.(pair tensor tensor) (ids, x) T.tensor f as_floats)
        (fun y -> equal ~msg:"jit" (array float_exact) eager (y ()))
  | _ -> assert false

(* A case's products compile to one program. *)
let law_experts cs =
  Compiled.here ();
  Batch.checks (List.map experts cs)

(* Fully sharded training *)

(* Fully sharded training of [layers] layers [relu (h w)] of [d] by [d]
   float32 weights over [n] devices: parameters, gradients and Adam's two
   moments cut along axis 0, the batch cut along axis 0 too, each layer a
   call forward, one backward by [vjp] and one updating its weights and
   moments, its weights placed whole on every device where a call reads
   them. Every call compiles, the update given its state donated. [step] runs
   the forward over every layer, keeping each layer's output, then the
   backward and the update layer by layer from the last. *)
let test_sharded_bound ~n ~d ~layers () =
  let batch = 64 in
  let ds =
    List.init n (fun k ->
        let name = Printf.sprintf "rune-sharded-%d-%d-%d" n d k in
        Result.get_ok (Rig.software name))
  in
  let module S = (val Nx_support.devices ds) in
  let fill i k =
    Array.init k (fun j -> 0.1 *. sin (Float.of_int ((i * 7919) + j)))
  in
  let split k xs = Nx.place (S.split ~axis:0) (Nx.create f32 [| k; d |] xs) in
  let layer (w, h) =
    let y = Nx.matmul h (Nx.place S.on w) in
    Nx.maximum y (Nx.zeros_like y)
  in
  let two = T.(pair tensor tensor) in
  let forward = Rune.jit T.(two @-> returns tensor) layer in
  let backward =
    Rune.jit
      T.(two @-> tensor @-> returns two)
      (fun wh dy -> snd (Rune.vjp two T.tensor layer wh) dy)
  in
  let adam (w, (m, v)) g =
    let m = Nx.add (Nx.mul_s m 0.9) (Nx.mul_s g 0.1) in
    let v = Nx.add (Nx.mul_s v 0.999) (Nx.mul_s (Nx.mul g g) 0.001) in
    (Nx.sub w (Nx.mul_s (Nx.div m (Nx.add_s (Nx.sqrt v) 1e-3)) 1e-3), (m, v))
  in
  let state = T.(pair tensor (pair tensor tensor)) in
  let update = Rune.jit T.(state @-> tensor @-> returns state) adam in
  let w = Array.init layers (fun l -> split d (fill l (d * d))) in
  let mv = Array.map (fun w -> (Nx.zeros_like w, Nx.zeros_like w)) w in
  let g = Array.map Nx.zeros_like w in
  let x = split batch (fill layers (batch * d)) in
  let compiled name f =
    let before = Rune.evaluations () in
    let r = f () in
    Compiled.here ();
    equal ~msg:(name ^ " compiled") int 0 (Rune.evaluations () - before);
    r
  in
  let step () =
    let h = Array.make (layers + 1) x in
    for l = 0 to layers - 1 do
      h.(l + 1) <- compiled "the forward" (fun () -> forward (w.(l), h.(l)))
    done;
    let dh = ref h.(layers) in
    for l = layers - 1 downto 0 do
      let gl, dl =
        compiled "the backward" (fun () -> backward (w.(l), h.(l)) !dh)
      in
      dh := dl;
      g.(l) <- gl;
      let m, v = mv.(l) in
      let w', mv' =
        compiled "the update" (fun () ->
            update (Nx.donate w.(l), (Nx.donate m, Nx.donate v)) gl)
      in
      w.(l) <- w';
      mv.(l) <- mv'
    done
  in
  (* Each device keeps its share of the weights, gradients and two moments.
     Beside the activations and their cotangent, closing a layer's gradient
     holds its partial sum, its share and a piece of at most 256 KiB from each
     device with the piece's sum. *)
  let layer = d * d * 4 and piece = 262144 in
  let share = 4 * layers * layer / n in
  let activations = (layers + 1) * batch * d * 4 / n in
  let bound = activations + ((n + 1) * (layer + Int.min layer piece) / n) in
  let run extra () =
    Memory.with_budget ds ~extra:(Fun.const extra) (fun () ->
        List.iter
          (fun r -> equal ~msg:(Rig.name r) int share (Rig.allocated r))
          ds;
        step ())
  in
  let here d = List.exists (Rig.equal d) ds in
  step ();
  (match run bound () with
  | () -> ()
  | exception Rig.Out_of_memory (r, bytes) when here r ->
      failf "%s requested %d bytes with a budget of %d" (Rig.name r) bytes
        (share + bound));
  (* Gathering the weights alone takes a layer. Run the refusal last since it
     can consume donated state without returning its replacement. *)
  raises_match ~msg:"a layer beside the activations"
    (function Rig.Out_of_memory (r, _) -> here r | _ -> false)
    (run (layer + activations));
  ignore (Sys.opaque_identity (w, mv, g, x))

(* In-place updates

   A step that writes each of three donated arguments from the others, as a
   swap, a rotation or a crossed update does, gives eager's bits: its call
   reads each argument as it was given, though it writes over it. In a scan,
   the step updates three rows of the carry so. Values are small integers,
   whose sums are exact. *)

type term = Plain of int | Flipped of int | Summed of int

type update = term list array (* Each output's terms, of three inputs. *)

let updates =
  let open Gen in
  let term =
    let* j = int_range 0 2 in
    of_list [ Plain j; Flipped j; Summed j ]
  in
  let output = list ~size:(int_range 1 2) term in
  (let+ a = output and+ b = output and+ c = output in
   [| a; b; c |])
  |> with_pp (fun ppf u ->
      Array.iteri
        (fun i ts ->
          Format.fprintf ppf "%d := %s; " i
            (String.concat " + "
               (List.map
                  (function
                    | Plain j -> string_of_int j
                    | Flipped j -> Printf.sprintf "flip %d" j
                    | Summed j -> Printf.sprintf "sum %d" j)
                  ts)))
        u)

let apply (u : update) xs =
  let term = function
    | Plain j -> xs.(j)
    | Flipped j -> Nx.flip xs.(j)
    | Summed j -> Nx.add (Nx.zeros_like xs.(j)) (Nx.sum xs.(j))
  in
  Array.mapi
    (fun i ts ->
      List.fold_left
        (fun acc t -> Nx.add acc (term t))
        (Nx.add_s (term (List.hd ts)) (Float.of_int i))
        (List.tl ts))
    u

let inputs () =
  Array.init 3 (fun i ->
      v (Array.init 4 (fun k -> Float.of_int (((k * 3) + (i * 5)) mod 7))))

(* Whether some output reads an input another output writes over. *)
let crossed (u : update) =
  let reads i =
    List.map (function Plain j | Flipped j | Summed j -> j) u.(i)
  in
  List.exists (fun i -> List.exists (fun j -> j <> i) (reads i)) [ 0; 1; 2 ]

let three = T.(pair (pair tensor tensor) tensor)

let law_update u =
  Compiled.here ();
  cover "an output reads another argument" (crossed u);
  let f ((a, b), c) =
    match apply u [| a; b; c |] with
    | [| a; b; c |] -> ((a, b), c)
    | _ -> assert false
  in
  let all ((a, b), c) = List.map bits [ a; b; c ] in
  let eager =
    let xs = inputs () in
    all (f ((xs.(0), xs.(1)), xs.(2)))
  in
  let jitted =
    compiled (fun () ->
        let xs = Array.map Nx.donate (inputs ()) in
        all (Rune.jit T.(three @-> returns three) f ((xs.(0), xs.(1)), xs.(2))))
  in
  equal (outcome_t (list bits_t)) (Value eager) jitted

let law_update_scan u =
  Compiled.here ();
  let step c _ =
    let rows = Array.init 3 (fun i -> Nx.get [ i ] c) in
    let c' = Nx.stack (Array.to_list (apply u rows)) in
    (c', Nx.sum c')
  in
  let scan c = Rune.scan' step ~init:c (Nx.zeros f32 [| 3; 1 |]) in
  let init () = Nx.stack (Array.to_list (inputs ())) in
  let run g =
    let c, ys = g (init ()) in
    [ bits c; bits ys ]
  in
  let eager = run scan in
  let jitted =
    compiled (fun () ->
        run (Rune.jit T.(tensor @-> returns (pair tensor tensor)) scan))
  in
  equal (outcome_t (list bits_t)) (Value eager) jitted

(* Multiply-adds of narrow floats: eager and compiled, fma at a float narrower
   than float32 is its exact value rounded once, as Exact's integers round it,
   where a float32 would round first. *)

type narrow = Narrow : (float, 's) Nx.dtype -> narrow

let narrows =
  Nx.Dtype.
    [
      Narrow Float16;
      Narrow Bfloat16;
      Narrow Float8_e4m3fn;
      Narrow Float8_e5m2;
      Narrow Float4_e2m1fn;
    ]

let narrow_fmas =
  Gen.pair
    (Gen.of_list ~pp:(fun ppf (Narrow dt) -> Nx.Dtype.pp ppf dt) narrows)
    Gen.int

let law_narrow_fma (Narrow dt, seed) =
  Compiled.here ();
  let f = Exact.format dt in
  let a, b, c = Kernels_cases.Narrow_fma.operands f seed in
  Kernels_cases.Narrow_fma.covers (Nx.Dtype.name dt) f a b c;
  let v x = Nx.create dt [| Array.length x |] x in
  let misses y =
    Kernels_cases.Narrow_fma.misses f a b c (Nx.to_array (Nx.cast f64 y))
  in
  equal ~msg:"eager" (list string) [] (misses (Nx.fma (v a) (v b) (v c)));
  let fma =
    Rune.jit T.(tensor @-> tensor @-> tensor @-> returns tensor) Nx.fma
  in
  let before = Rune.evaluations () in
  let y = fma (v a) (v b) (v c) in
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal ~msg:"compiled" (list string) [] (misses y)

(* Transforms at chosen frequencies

   A compiled zoom_fft compiles its chirps, leaves of nx's program, into
   the call's kernels, and transforms by the compiler's algorithm. Each of
   eager and the compiled call is within Nx.zoom_fft's bound of the exact
   transform, eager with nx.cpu's constants and the compiled call with
   rune.mli's, both with the chirps' error [δ], so the two differ by at
   most the sum. Each row is one dtype and one step: the small
   denominators 1/2 and 1/3, where the bound is nearest its worst case,
   and a generic step for each dtype. *)

type zoom =
  | Zoom : {
      dt : (Complex.t, 's) Nx.dtype;
      wide : bool;  (** complex128 *)
      n : int;
      m : int;
      start : float;
      step : float;
    }
      -> zoom

let zooms =
  [
    Zoom
      { dt = Nx.complex64; wide = false; n = 17; m = 9; start = 0.1;
        step = 0.5 };
    Zoom
      { dt = Nx.complex128; wide = true; n = 12; m = 20; start = -0.3;
        step = 1. /. 3. };
    Zoom
      { dt = Nx.complex64; wide = false; n = 24; m = 24; start = 0.37;
        step = -0.0123 };
    Zoom
      { dt = Nx.complex128; wide = true; n = 1; m = 5; start = 0.9;
        step = 0.271 };
  ]

let zoom_id (Zoom z) =
  Format.asprintf "%a, %d points, %d frequencies, step %g" Nx.pp_dtype z.dt
    z.n z.m z.step

(* The least power of two at least [k], and its exponent. *)
let points k =
  let rec up l p = if l >= k then (l, p) else up (2 * l) (p + 1) in
  up 1 0

(* Nx.zoom_fft's worst-case bound in units of [u ‖x‖₂], for transforms of
   constants [e] and chirps of error [delta]. *)
let zoom_bound ~e ~delta n m =
  let k = Float.of_int (n + m - 1) in
  ((3. *. e) +. (4. *. delta) +. (3. *. sqrt 5.) +. 1.) *. k

let zoom_parts n =
  Array.init n (fun j ->
      let t = Float.of_int j in
      { Complex.re = sin (0.7 *. t) +. 0.25; im = cos (1.3 *. t) })

let zoom_call (Zoom z) =
  Batch.call T.tensor
    (Nx.create z.dt [| z.n |] (zoom_parts z.n))
    T.tensor
    (Nx.zoom_fft ~start:z.start ~step:z.step z.m)
    Nx.to_array

(* The rows compile as one program. *)
let zooms = Batch.table ~per:4 zoom_call zooms

let law_zoom (Zoom z, compiled) =
  Compiled.here ();
  let x = Nx.create z.dt [| z.n |] (zoom_parts z.n) in
  let eager = Nx.to_array (Nx.zoom_fft ~start:z.start ~step:z.step z.m x) in
  let jitted = compiled () in
  let p = Float.of_int (snd (points (z.n + z.m - 1))) in
  let eager_e = (8. *. p *. 2. *. sqrt 2.) +. 8. in
  let compiled_e = if p = 0. then 0. else (16. *. p) -. 15. in
  let u = if z.wide then 0x1p-53 else 0x1p-24 in
  let delta = if z.wide then (2.5 *. Float.pi) +. (2. *. sqrt 2.) else 1. in
  let norm a = sqrt (Array.fold_left (fun s c -> s +. Complex.norm2 c) 0. a) in
  let bound =
    (zoom_bound ~e:eager_e ~delta z.n z.m
    +. zoom_bound ~e:compiled_e ~delta z.n z.m)
    *. u *. norm (Nx.to_array (Nx.cast Nx.complex128 x))
  in
  let diff = norm (Array.map2 Complex.sub eager jitted) in
  at_most float_exact ~than:bound diff

let () =
  exit
    (run "rune jit"
       [
         group "Compilation"
           [
             test "a read raises naming Rune.jit" test_read;
             test "a keyless draw raises naming Rune.jit" test_keyless;
             test "captures are read as they were traced" test_captures;
             test "a call's arguments and results keep their structure"
               test_structures;
             test "a jit inside a jit is staged into the outer program"
               test_nested;
             test "a shortcut over a capture stages" test_shortcut_captures;
             test "errors name the entry point" test_errors;
             Windtrap.cases
               "a value of another interpretation is refused by its owner's \
                name, or in nx's words"
               ~id:(fun (name, _, _) -> name)
               owner_rows test_owner;
             test "a raise keeps its backtrace" test_backtrace;
           ];
         group "Parts stored mapped"
           [
             prop ~examples:Epilogues.examples
               "a product read in parts through maps compiles to eager's bits"
               Epilogues.gen
               (Epilogues.law (module Nx.Host));
             test
               "parts that divide integers outside their rows give eager's \
                values" (fun () -> Epilogues.divided (module Nx.Host));
           ];
         group "Keys"
           [
             stateful ~count:10 ~steps:8
               "a call finds the program of its key's variant"
               (cache_commands ~variants:true);
             stateful ~domains:2 ~count:10 ~steps:8
               "calls on two domains retrace iff their key is new"
               (cache_commands ~variants:false);
             test "two threads of a domain trace once" test_threads;
             stateful ~count:300 ~steps:10
               "a call retraces iff its shape and its trace's answers are new"
               (placed_commands ~demand:true);
             stateful ~domains:2 ~count:10 ~steps:8
               "calls on two domains retrace iff their shape and their trace's \
                answers are new"
               (placed_commands ~demand:false);
             prop ~count:5
               "jit of a scope at its argument key is the scope eagerly"
               (Batch.drawn 8 (Gen.triple Gen.int scope_draws scope_shapes))
               law_scoped;
             test "a constant key draws the same each call" test_constant_key;
             prop "a key argument draws eager's values, one program per shape"
               (Gen.pair Gen.int Gen.int) law_key_argument;
             test "a mark of a loss traced outside the map is made inside"
               test_mark_after_grad;
             prop ~count:30
               "a marked loss gives eager's values under grad and a map in \
                either order"
               sketches law_marks;
             Windtrap.cases ~id:fst "a caught raise outside the map is keyed"
               caught_raises law_caught_raise;
             test "a program reading a map's name derives apart" test_named_maps;
             test "a program stacking lanes retraces per lane count"
               test_map_lanes;
           ];
         group "Compiled programs"
           [
             Windtrap.cases "permute compiles to eager's images"
               ~id:(fun (n, first) -> Printf.sprintf "n = %d from %d" n first)
               [ (1, 0); (2, 0); (10, 7); (10, (1 lsl 31) - 3) ]
               law_permute;
             Windtrap.cases
               "a window of an arange past 2^31 elements compiles to its values"
               ~id:(fun (n, first) ->
                 Printf.sprintf "%d elements from %d" n first)
               [
                 ((1 lsl 31) + 5, (1 lsl 31) - 2);
                 ((1 lsl 32) + 3, (1 lsl 32) - 2);
               ]
               law_long_window;
             test "a result lies where eager puts it" test_placements;
             test
               "a structure placed from its walk compiles to eager's placement"
               test_placed_structure;
             prop ~count:13
               "a constant placed where the program computes is copied there"
               (Batch.drawn 8 placed_cases)
               law_placed;
             test "a call over placed values copies nothing" test_placed_calls;
             test
               "a constant result off the program's device lies where the \
                constant does"
               test_constant_result;
             test "a constant result on a sibling device is fresh memory there"
               test_sibling_constant;
             test "results are fresh" test_fresh;
             test "a call under MACHINE_CODE compiles a variant of its own"
               test_renderers;
             Windtrap.cases
               "reductions of one axis give eager's values where a sum's last \
                block is short"
               ~id:(fun (on, rs) ->
                 let by = if on then "" else ", by Clang" in
                 String.concat ", " (List.map fst rs) ^ by)
               (List.concat_map
                  (fun on -> List.map (fun rs -> (on, rs)) orders)
                  [ true; false ])
               law_short_blocks;
             test "an argument off 16 bytes binds where it lies" test_phase;
             test "a view off 16 bytes is read in place" test_views_in_place;
             prop "a first call lowers once at phase 0 on one device"
               first_cases law_first_lowering;
             test "a stack compiles to eager's bits at any number of rows"
               test_stack;
             prop ~count:5
               ~examples:(Batch.chunks 8 Assemblies.examples)
               "an assembly on the host compiles to eager's bits"
               (Batch.drawn 8 (Gen.with_pp Assemblies.pp Assemblies.gen))
               (Assemblies.laws (module Nx.Host));
             test
               "a stack of loops' four-bit rows of sixteen gives eager's values"
               (fun () ->
                 Compiled.here ();
                 Assemblies.packed_rows (module Nx.Host));
             test "a stack of computing rows holds its result alone"
               test_stack_memory;
             test "views apart over their background hold no storage"
               test_selection_memory;
             test "an assembly a scan's step stacks is built in its row"
               test_stacked_assembly;
             test "a concatenation of doubled rows compiles at any count"
               test_doubled_rows;
             test "a scatter of keys into a donated pool gives eager's bits"
               test_scatter_in_place;
             test "crossed assemblies of computed pieces compile" test_crossed;
             test "a loop's step assembles its carry anew" test_loop_assembly;
             test "two assemblies of alike pieces compile" test_alike_assemblies;
             prop ~count:8 ~examples:repeat_examples
               "an assembly of a value at several regions gives eager's bits"
               (Batch.drawn 8 (Gen.with_pp pp_repeat repeat_cases))
               law_repeats;
             prop ~count:24 ~examples:sliced_examples
               "a scatter at a slice of a capture sliced again gives eager's \
                values"
               sliced_cases law_sliced;
             test
               "a gather's gradient at a slice of a capture sliced again gives \
                eager's"
               test_sliced_grad;
             test "a scatter into a fresh target holds its result alone"
               test_scatter_held;
             prop ~count:6
               ~examples:(Batch.chunks 8 widened_examples)
               "a widened result of a remat or a scan's step gives eager's bits"
               (Batch.drawn 8 widened_cases)
               law_widened;
             test
               "a scan's widened output is stored narrow where read, at its \
                type where returned"
               test_widened_scan;
             test
               "a scan's output widened from any narrower dtype is stored \
                narrow"
               test_widened_kinds;
             test
               "a scan reads a stored value or its cast in place, moved or not"
               test_stored_rows;
             test "a loop reads a widening narrow wherever its source lies"
               test_widened_inputs;
             test "a step reads a widened capture at the narrower type"
               test_widened_captures;
             test
               "a widened output a scan's step reads or stacks twice is stored \
                narrow once"
               test_widened_shared;
             test
               "a remat's widened gradient is stored narrow where read, at its \
                type where returned"
               test_widened_remat;
             test "a reverse scan stacks a widened gradient narrow"
               test_widened_scan_gradient;
             test
               "a scan stacks a widened row a nested construct computes narrow"
               test_widened_nested_rows;
           ];
         group "Search"
           [
             prop "a function searched at a width gives eager's bits"
               searched_cases law_searched;
           ];
         group "Donation"
           [
             test "a compiled call writes its donated state in place"
               (test_in_place ~checked:false);
             prop ~count:50 ~examples:donating_examples
               "a call over cut values gives the bits it gives undonated"
               donating_case law_donating;
             test "a donated argument is consumed" test_consumed;
             test "a value donated inside a transformation dies there"
               test_dies_inside;
             test "a donation in a construct's function happens at the trace"
               test_dies_in_construct;
             test "a capture read and then donated computes as eagerly"
               test_read_then_donated;
             test "a capture donated after a call is the one it read"
               test_donated_after_call;
             test "a donated capture met again raises" test_met_again;
             test "a result takes a donated argument's memory" test_lending;
             test "a loop's carry takes a donated argument's memory"
               (fun () -> Donations.carry (module Nx.Host));
             test "a shared donor lends nothing" test_shared;
             prop ~count:13
               ~examples:(Batch.chunks 8 donation_examples)
               "donation keeps the values"
               (Batch.drawn 8 donation_cases)
               law_donation;
             prop ~count:30 "a donated matrix updated in places is eager's"
               (Batch.drawn 8 update_cases)
               law_updates;
             prop ~count:25
               ~examples:(Batch.chunks 4 state_examples)
               "a step over donated leaves keeps the values"
               (Batch.drawn 4 state_cases)
               law_states;
             test "a step's results lend in an order of their stores"
               test_states;
             Donations.programs
               "two programs called in turn on one donated cache keep it in \
                place"
               (fun () ->
                 Nx.devices [ Result.get_ok (Rig.software "rune-programs") ]);
             test "an argument a remat's backward pass reads lends"
               test_remat_lends;
             test "a result that takes no memory reads a lent one's store"
               test_readers;
             test "a stored value a lent result returns is computed there"
               test_lent_stage;
             test "a contraction's init lends where its operands do not"
               test_contract_init;
             test "a scatter's target lends" test_scatter_lends;
             test "a scatter whose updates read its target takes it"
               test_scatter_reads_target;
             prop ~count:20 ~examples:lending_examples
               "a step over many leaves gives eager's values, donated or not"
               (lending_cases ~cuts:true ~sizes:[ 1; 2; 3; 5; 300 ])
               law_lending_values;
             prop ~count:20
               ~examples:(List.filter (fun c -> not c.cut) lending_examples)
               "results take leaves as the greatest set of pairs does"
               (lending_cases ~cuts:false ~sizes:[ 2; 3; 5 ])
               law_lending_pairs;
             test "a scatter combines in a donated target" test_long_donated;
             test "a scatter returned twice takes a donated target once"
               test_long_twice;
             test "a scatter into a donated target reshaped combines there"
               test_long_flat;
             test "a step's donated pools are written in their own memory"
               test_pools;
             test "one handle at two leaves is read at both" test_two_leaves;
             test "a donated leaf returned unchanged keeps its values"
               test_returned_leaf;
             test "a captured value another call donates reads as traced"
               test_captured_donor;
           ];
         group "Checks"
           [
             test "checks raise as eagerly" test_checks;
             prop
               "a drawn check raises as eagerly, off the host at the next wait"
               deferred_cases law_deferred;
             stateful "waits raise failing calls' checks oldest first"
               pending_commands;
             test "a failing construct off the host raises at the next wait"
               test_deferred_failures;
             test "a check on another set raises at a wait there"
               test_check_elsewhere;
           ];
         group "the first row of a batch, whatever the other rows hold"
           (Nx_rows_support.tests ~count:10
              { compile = Compiled.jit }
              (fun () ->
                Compiled.here ();
                (module Nx.Host)));
         group "Numerics"
           [
             prop ~count:13 "jit gives eager's bits for exact functions"
               (Batch.drawn 8 cases) law;
             prop ~count:13
               "jit gives eager's bits for exact functions at every dtype"
               (Batch.drawn 8 any_cases) law_any;
             prop ~count:13 ~examples:negative_zeros_at
               "a sum gives eager's bits, an init's included, at every float \
                dtype"
               exact_sums law_exact_sums;
             prop ~count:3
               ~examples:(Batch.chunks 32 bitcast_examples)
               "a bitcast gives eager's bits"
               (Batch.drawn 8 bitcast_cases)
               law_bitcast;
             prop ~count:12 ~examples:running_examples
               "a running sum of a widening bitcast gives eager's bits"
               running_bitcasts law_running_bitcast;
             prop ~count:3
               ~examples:(Batch.chunks 16 Int_casts.examples)
               "an integer cast to a float gives eager's bits"
               (Batch.drawn 8 (Gen.with_pp Int_casts.pp Int_casts.gen))
               (Int_casts.laws (module Nx.Host));
             prop ~count:3
               ~examples:(Batch.chunks 45 Wraps.examples)
               "integer arithmetic at its type's edges gives eager's values"
               (Batch.drawn 8 (Gen.with_pp Wraps.pp Wraps.gen))
               (Wraps.laws (module Nx.Host));
             prop ~count:8
               ~examples:(Batch.chunks 16 shift_examples)
               "rshift is the integer shift at every dtype, eager and compiled"
               (Batch.drawn 8 shift_cases)
               law_rshift;
             test "integer constants keep their bits and wrap"
               test_int_constants;
             test "a square of a product whose constant squares to 0 is 0"
               test_square_wraps;
             test "an integer maximum of a running sum wraps" test_wrapped_max;
             test "nested maxima of padded 4-bit floats give eager's bits"
               test_padded_maxima;
             Windtrap.cases "a selection of a value and a zero is exact"
               ~id:(fun (c, _) -> Format.asprintf "%a" pp_zero_selection c)
               zero_selections test_zero_selection;
             prop ~count:16
               ~examples:(Batch.chunks 8 Widened_zeros.examples)
               "a selection of a zero and a widened float or a product of them \
                gives eager's bits"
               (Batch.drawn 8 Widened_zeros.gen)
               (Widened_zeros.laws ~float64:true (module Nx.Host));
             test "a selection of a minimum against its constant is exact"
               test_nested_minimum;
             test "roundeven is exact" test_roundeven;
             test "a cast to an 8-bit float gives eager's bits at its bounds"
               test_fp8_bounds;
             prop ~count:13 "nan_to_num gives eager's bits at every dtype"
               (Batch.drawn 8 nan_cases) law_nan_to_num;
             test "special values are exact" test_specials;
             prop ~count:13 "a unary function gives eager's bits"
               (Batch.drawn 8 unary_cases)
               law_unary;
             test "log10 gives eager's bits" test_log10;
             prop "log and asinh give eager's bits at float32's edges"
               float32_edges law_log_asinh;
             prop ~count:13
               ~examples:(Batch.chunks 8 sum_examples)
               "a sum is within its bound" (Batch.drawn 8 sum_cases) law_sum;
             test "a long sum holds the blocked bound" test_long_sum;
             test "a weight gradient holds the blocked bound"
               test_long_contraction;
             prop ~count:6
               ~examples:(Batch.chunks 4 segmented_f32_examples)
               "a segmented contraction gives eager's values"
               (Batch.drawn 4 (segmented_cases ()))
               law_segmented;
             prop ~count:3
               ~examples:
                 (Batch.chunks 4 (segmented_examples (Nx.Dtype.Any f64)))
               "a segmented contraction's gradients give eager's values"
               (Batch.drawn 4 (segmented_cases ~dts:[ Nx.Dtype.Any f64 ] ()))
               law_segmented_grad;
             prop ~count:96
               "a group's weight gradient keeps its bits whatever the other \
                groups' counts"
               group_grads law_group_grad;
             prop ~count:4
               ~examples:(Batch.chunks 4 experts_examples)
               "experts applied give eager's values"
               (Batch.drawn 4 experts_cases)
               law_experts;
             prop ~count:10
               ~examples:(List.map (fun d -> (d, 1)) narrows)
               "fma rounds once at floats narrower than float32, eager and \
                compiled"
               narrow_fmas law_narrow_fma;
             prop ~count:40
               "a step updating its donated arguments from each other gives \
                eager's bits"
               updates law_update;
             prop ~count:20
               "a scan updating rows of its carry from each other gives \
                eager's bits"
               updates law_update_scan;
             prop ~count:5
               ~examples:(Batch.chunks 4 scan_examples)
               "an associative scan over a tuple gives eager's bits"
               (Batch.drawn 4 scan_cases) law_scan;
             prop ~count:2
               ~examples:(Batch.chunks 8 Prefixes.examples)
               "a running operation's prefix is the prefix of its result"
               (Batch.drawn 4 (Gen.with_pp Prefixes.pp Prefixes.gen))
               (Prefixes.laws (module Nx.Host));
             prop ~count:8 "a numbering gives eager's results"
               (Batch.drawn 4 unique_cases)
               law_unique;
             prop ~count:13 "a search along lanes gives eager's counts"
               (Batch.drawn 8 lanes_cases)
               law_lanes;
             prop ~count:12
               "a uint4 sort along the last axis of every other row and \
                column, flipped, gives eager's codes"
               strided_sorts law_strided_sort;
             prop ~count:10
               "a value stored or computed again in its readers gives eager's \
                bits"
               (Batch.drawn 4 recomputed_cases)
               law_recomputed;
             prop ~count:40 ~examples:Shared_values.examples
               "a sum two results read is one value" Shared_values.gen
               (Shared_values.law (module Nx.Host));
             prop ~count:3
               ~examples:(Batch.chunks 8 Scatters.examples)
               "a scatter compiles to eager's values"
               (Batch.drawn 4 (Gen.with_pp Scatters.pp Scatters.gen))
               (Scatters.laws (module Nx.Host));
             Windtrap.cases
               ~id:(Format.asprintf "%a" Unreached.pp)
               "a scatter keeps the bits of each element no update lands on"
               Unreached.cases
               (Unreached.law ~batched:Unreached.cases (module Nx.Host));
             test "a gather's gradient into fewer positions compiles"
               test_dense_scatter;
             Windtrap.cases
               "a take's gradient at positions of several axes is its \
                flattening's, in bits and in bytes held"
               ~id:(Printf.sprintf "along axis %d")
               [ 0; 1 ] test_wide_take_grad;
             test
               "a range gather of a table at lanes of runs holds no copy of \
                the table a lane"
               test_lanes_of_runs;
             test "nx.quant's decodes compile" test_quant_decodes;
             test
               "a compiled complex product with a packed matrix is that of its \
                decoded values"
               test_complex_quants;
             Windtrap.cases
               "an MXFP4 product is within its bound of the exact one"
               ~id:(Format.asprintf "%a" Mxfp4_products.pp)
               Mxfp4_products.cases
               (Mxfp4_products.law ~batched:Mxfp4_products.cases
                  (module Nx.Host));
             Windtrap.cases
               "an MXFP4 product of bfloat16 rows decodes each code at each \
                scale exactly"
               ~id:(Format.asprintf "%a" Mxfp4_products.pp_decode)
               Mxfp4_products.decodes
               (Mxfp4_products.decode_law (module Nx.Host));
             test "an MXFP4 dequant decodes each code at each scale exactly"
               (Mxfp4_products.dequant_law (module Nx.Host));
             Windtrap.cases "zoom_fft compiles within both bounds of eager"
               ~id:(fun (z, _) -> zoom_id z)
               zooms law_zoom;
           ];
         group "Transformations of compiled calls"
           [
             stateful ~count:20 ~steps:8
               "a derived program is made iff its derivation is new"
               derivation_commands;
             stateful ~domains:2 ~count:10 ~steps:8
               "derivations on two domains trace once per key" shared_commands;
             test "the function runs once per key under every derivation"
               test_once_per_key;
             test "a derived call is staged under an enclosing jit" test_inlined;
             test "the known part of a call forwards its arguments"
               test_forwarded;
             test "a forwarded donated argument lives on for the pullback"
               test_forwarded_donation;
             test "a moved value is kept at its fewest bytes" test_moved_kept;
             prop "grad over moved values is the function's" moved_cases
               law_moved;
             test "compositions around a call give eager's values"
               test_compositions;
             test "a call derives apart for its seeds' tangents"
               test_seed_tangents;
           ];
         group "Loops and rules"
           [
             test "a custom rule or a remat compiles with its program"
               test_constructs;
             test "a call in a construct stays a call" test_calls_stay;
             test "a call over a step's variables reads the map's lane index"
               test_inlined_in_step;
             test "a loop's checks raise as the steps written out"
               test_loop_checks;
             test "an iterate stops at the program's first failure"
               test_loop_stops;
             prop "drawn loops' checks raise as the steps written out"
               checked_loops law_checked_loop;
             test "a total in a compiled loop adds as eagerly" test_loop_totals;
             test "an iterate in a step compiles with the loop"
               test_nested_iterate;
             test "an iterate's derived loops compile" test_derived_iterates;
             test "a loop reads a value the program stores where it lies"
               test_loop_reads_stored;
           ];
         group "Evaluated programs"
           [
             test "an evaluated call writes its donated state in place"
               (test_in_place ~checked:true);
             test "an evaluated program lets each value go"
               test_evaluated_memory;
             test "an evaluated program consumes its donations"
               test_evaluated_donation;
             test "an evaluated program places a donation of no elements"
               test_evaluated_empty_placed;
             test "a repeated result takes an empty donation once"
               test_empty_donor;
             group "Fully sharded"
               [
                 Windtrap.cases
                   "a fully sharded training step holds at most its bound"
                   ~id:(fun (n, d) ->
                     Printf.sprintf "four layers of %d over %d devices" d n)
                   [ (2, 512); (4, 512); (8, 512); (2, 128); (4, 256) ]
                   (fun (n, d) ->
                     Compiled.here ();
                     test_sharded_bound ~n ~d ~layers:4 ());
               ];
           ];
       ])
