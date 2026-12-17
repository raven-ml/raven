(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Witness

type cmp = Lt | Le | Eq | Ne
type use = Alone | Flagged | Beside | Nested | Product
type operand = Widened | Times | Square

type t =
  | Case : {
      narrow : (float, 'a) Nx.dtype;
      wide : (float, 'b) Nx.dtype;
      z : float;
      operand : operand;
      cmp : cmp;
      zero_first : bool;
      value_first : bool;
      use : use;
      narrowed : bool;
      n : int;
      pattern : float array;
    }
      -> t

let lengths = [ 1; 2; 32; 37; 65536 ]
let uses = [ Alone; Flagged; Beside; Nested; Product ]

let use_name = function
  | Alone -> "alone"
  | Flagged -> "beside p"
  | Beside -> "beside where p x' 1"
  | Nested -> "in where p x' m"
  | Product -> "times where p x' 1"

let cmp_name = function Lt -> "<" | Le -> "<=" | Eq -> "=" | Ne -> "<>"
let operands = [ Widened; Times; Square ]

let operand_name = function
  | Widened -> "x'"
  | Times -> "x' * y'"
  | Square -> "y' * y'"

type widening = W : (float, 'a) Nx.dtype * (float, 'b) Nx.dtype -> widening

let make (W (narrow, wide)) ~z ~operand ~cmp ~zero_first ~value_first ~use
    ~narrowed ~n ~pattern =
  Case
    {
      narrow;
      wide;
      z;
      operand;
      cmp;
      zero_first;
      value_first;
      use;
      narrowed;
      n;
      pattern;
    }

let widenings =
  [
    W (Nx.float16, Nx.float32);
    W (Nx.bfloat16, Nx.float32);
    W (Nx.float16, Nx.float64);
    W (Nx.bfloat16, Nx.float64);
    W (Nx.float32, Nx.float64);
  ]

let widening_name (W (narrow, wide)) =
  Format.asprintf "%a to %a" Nx.pp_dtype narrow Nx.pp_dtype wide

let pp ppf
    (Case
       {
         z;
         operand;
         cmp;
         zero_first;
         value_first;
         use;
         narrowed;
         n;
         pattern;
         narrow;
         wide;
       }) =
  let a, b = if zero_first then ("z", "s") else ("s", "z") in
  Format.fprintf ppf
    "%s, z = %h, s = %s, m = where (%s %s %s) %s, %s%s, %d of [%a]"
    (widening_name (W (narrow, wide)))
    z (operand_name operand) a (cmp_name cmp) b
    (if value_first then "s z" else "z s")
    (use_name use)
    (if narrowed then ", narrowed" else "")
    n
    (Format.pp_print_array
       ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
       (fun ppf x -> Format.fprintf ppf "%h" x))
    pattern

(* The constants other than zeros a selection is drawn against. *)
let constants = [ 1.; -1.; Float.infinity; Float.neg_infinity ]

let gen =
  let open Gen in
  let value =
    frequency
      [
        (8, constant (-0.));
        (1, of_list [ 0.; Float.nan; Float.infinity; Float.neg_infinity ]);
        (1, of_list [ -1.; 1.; 0x1p-20; -0x1p-20 ]);
      ]
  in
  (let* w = of_list widenings
   and+ z = frequency [ (4, of_list [ 0.; -0. ]); (1, of_list constants) ]
   and+ operand = of_list operands
   and+ cmp = of_list [ Lt; Le; Eq; Ne ]
   and+ zero_first = bool
   and+ value_first = bool in
   let+ use = of_list uses
   and+ narrowed = bool
   and+ n = of_list lengths
   and+ pattern = array ~size:(int_range 1 4) value in
   make w ~z ~operand ~cmp ~zero_first ~value_first ~use ~narrowed ~n ~pattern)
  |> with_pp pp

(* For each widening, [z < x' ? z : x'] at [z = 0.] with each use, and of a
   product, [z < s ? s : z] at [z = -0.] and [s < z ? s : z] at [z = 0.] alone,
   over [-0.] and [0.]; and of a product of float16s through float32 and of
   float32s through float64, each order of the comparison and of the arms
   against each of {!constants}, over NaN. *)
let examples =
  let at w ~z ~operand ~zero_first ~value_first ~use ~pattern =
    List.map
      (fun n ->
        make w ~z ~operand ~cmp:Lt ~zero_first ~value_first ~use ~narrowed:true
          ~n ~pattern)
      [ 1; 32 ]
  in
  let nans w =
    List.concat_map
      (fun z ->
        List.concat_map
          (fun (zero_first, value_first) ->
            at w ~z ~operand:Times ~zero_first ~value_first ~use:Alone
              ~pattern:[| Float.nan; -0. |])
          [ (true, true); (true, false); (false, true); (false, false) ])
      constants
  in
  nans (W (Nx.float16, Nx.float32))
  @ nans (W (Nx.float32, Nx.float64))
  @ List.map
      (fun n ->
        make
          (W (Nx.float16, Nx.float32))
          ~z:0. ~operand:Widened ~cmp:Lt ~zero_first:true ~value_first:false
          ~use:Alone ~narrowed:true ~n ~pattern:[| -0. |])
      (List.filter (fun n -> n <> 1 && n <> 32) lengths)
  @ List.concat_map
      (fun w ->
        List.concat_map
          (fun use ->
            at w ~z:0. ~operand:Widened ~zero_first:true ~value_first:false ~use
              ~pattern:[| -0. |])
          uses
        @ List.concat_map
            (fun operand ->
              at w ~z:(-0.) ~operand ~zero_first:true ~value_first:true
                ~use:Alone ~pattern:[| 0.; -0. |]
              @ at w ~z:0. ~operand ~zero_first:false ~value_first:true
                  ~use:Alone ~pattern:[| -0.; 0. |])
            [ Times; Square ])
      widenings

let input (type a) (dt : (float, a) Nx.dtype) n pattern =
  let k = Array.length pattern in
  Nx.create dt [| n |] (Array.init n (fun i -> pattern.(i mod k)))

(* A case's float results at [wide] and the flags it outputs, [x'] the input
   widened and [y'] it reversed. *)
let outputs (type b) (Case c) (x' : (float, b, 'd) Nx.t) =
  let y' = Nx.flip x' in
  let v =
    match c.operand with
    | Widened -> x'
    | Times -> Nx.mul x' y'
    | Square -> Nx.mul y' y'
  in
  let z = Nx.scalar_like v c.z and one = Nx.scalar_like v 1. in
  let compare =
    match c.cmp with
    | Lt -> Nx.less
    | Le -> Nx.less_equal
    | Eq -> Nx.equal
    | Ne -> Nx.not_equal
  in
  let p = if c.zero_first then compare z v else compare v z in
  let m = if c.value_first then Nx.where p v z else Nx.where p z v in
  match c.use with
  | Alone -> ([ m ], [])
  | Flagged -> ([ m ], [ p ])
  | Beside -> ([ m; Nx.where p v one ], [])
  | Nested -> ([ Nx.where p v m ], [])
  | Product -> ([ Nx.mul m (Nx.where p v one) ], [])

let read (floats, flags) =
  let host t = Nx.place Nx.Host.on t in
  ( List.map (fun t -> bits (host t)) floats,
    List.map (fun t -> codes (host t)) flags )

let call (module S : Nx.Devices) (Case c as case) =
  let x = Nx.place S.on (input c.narrow c.n c.pattern) in
  let s () = Nx.Ptree.(pair (list tensor) (list tensor)) in
  let f x = outputs case (Nx.cast c.wide x) in
  if c.narrowed then
    let g x =
      let floats, flags = f x in
      (List.map (Nx.cast c.narrow) floats, flags)
    in
    Batch.call Nx.Ptree.tensor x (s ()) g read
  else Batch.call Nx.Ptree.tensor x (s ()) f read

let eager (Case c as case) =
  let x = input c.narrow c.n c.pattern in
  let floats, flags = outputs case (Nx.cast c.wide x) in
  if c.narrowed then read (List.map (Nx.cast c.narrow) floats, flags)
  else read (floats, flags)

let check supported (Case c as case) compiled =
  let seen = Array.sub c.pattern 0 (min c.n (Array.length c.pattern)) in
  let reached = Array.exists (fun x -> 1. /. x = Float.neg_infinity) seen in
  List.iter
    (fun l ->
      cover (Printf.sprintf "-0. over %d elements" l) (reached && c.n = l))
    lengths;
  List.iter
    (fun u -> cover ("-0. selected " ^ use_name u) (reached && c.use = u))
    uses;
  List.iter
    (fun (W (narrow, wide) as w) ->
      cover
        ("-0. from " ^ widening_name w)
        (reached && Nx.Dtype.equal c.narrow narrow && Nx.Dtype.equal c.wide wide))
    supported;
  List.iter
    (fun o ->
      cover ("-0. compared as " ^ operand_name o) (reached && c.operand = o))
    operands;
  let nan = Array.exists Float.is_nan seen in
  List.iter
    (fun z -> cover (Printf.sprintf "NaN compared with %h" z) (nan && c.z = z))
    constants;
  let floats, flags = compiled in
  let floats', flags' = eager case in
  List.iter2 (fun e y -> equal ~msg:"a float result" bits_t e y) floats' floats;
  List.iter2 (fun e y -> equal ~msg:"a flag" codes_t e y) flags' flags

let laws ~float64 (module S : Nx.Devices) cs =
  let supports dt = float64 || not (Nx.Dtype.equal dt Nx.float64) in
  let supported = List.filter (fun (W (_, wide)) -> supports wide) widenings in
  let cs = List.filter (fun (Case c) -> supports c.wide) cs in
  assume (cs <> []);
  Batch.each
    (call (module S))
    (fun c compiled -> check supported c (compiled ()))
    cs
