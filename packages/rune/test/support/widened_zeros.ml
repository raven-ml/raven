(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Witness

type cmp = Lt | Le | Eq | Ne
type use = Alone | Flagged | Beside | Nested | Product

type t =
  | Case : {
      narrow : (float, 'a) Nx.dtype;
      wide : (float, 'b) Nx.dtype;
      z : float;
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

(* Each widening, as a case's maker. *)
type make = {
  name : string;
  make :
    z:float ->
    cmp:cmp ->
    zero_first:bool ->
    value_first:bool ->
    use:use ->
    narrowed:bool ->
    n:int ->
    pattern:float array ->
    t;
}

let widening name narrow wide =
  let make ~z ~cmp ~zero_first ~value_first ~use ~narrowed ~n ~pattern =
    Case
      {
        narrow;
        wide;
        z;
        cmp;
        zero_first;
        value_first;
        use;
        narrowed;
        n;
        pattern;
      }
  in
  { name; make }

let widenings =
  [
    widening "float16 to float32" Nx.float16 Nx.float32;
    widening "bfloat16 to float32" Nx.bfloat16 Nx.float32;
    widening "float16 to float64" Nx.float16 Nx.float64;
    widening "bfloat16 to float64" Nx.bfloat16 Nx.float64;
    widening "float32 to float64" Nx.float32 Nx.float64;
  ]

let widening_name (Case { narrow; wide; _ }) =
  Format.asprintf "%a to %a" Nx.pp_dtype narrow Nx.pp_dtype wide

let pp ppf
    (Case { z; cmp; zero_first; value_first; use; narrowed; n; pattern; _ } as c)
    =
  let a, b = if zero_first then ("z", "x'") else ("x'", "z") in
  Format.fprintf ppf "%s, z = %h, m = where (%s %s %s) %s, %s%s, %d of [%a]"
    (widening_name c) z a (cmp_name cmp) b
    (if value_first then "x' z" else "z x'")
    (use_name use)
    (if narrowed then ", narrowed" else "")
    n
    (Format.pp_print_array
       ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
       (fun ppf x -> Format.fprintf ppf "%h" x))
    pattern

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
   and+ z = of_list [ 0.; -0. ]
   and+ cmp = of_list [ Lt; Le; Eq; Ne ]
   and+ zero_first = bool
   and+ value_first = bool in
   let+ use = of_list uses
   and+ narrowed = bool
   and+ n = of_list lengths
   and+ pattern = array ~size:(int_range 1 4) value in
   w.make ~z ~cmp ~zero_first ~value_first ~use ~narrowed ~n ~pattern)
  |> with_pp pp

let examples =
  List.concat_map
    (fun w ->
      List.concat_map
        (fun use ->
          List.map
            (fun n ->
              w.make ~z:0. ~cmp:Lt ~zero_first:true ~value_first:false ~use
                ~narrowed:true ~n ~pattern:[| -0. |])
            [ 1; 32 ])
        uses)
    widenings

let input (type a) (dt : (float, a) Nx.dtype) n pattern =
  let k = Array.length pattern in
  Nx.create dt [| n |] (Array.init n (fun i -> pattern.(i mod k)))

(* A case's float results at [wide] and the flags it outputs. *)
let outputs (type b) (Case c) (v : (float, b, 'd) Nx.t) =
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

let check (Case c as case) compiled =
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
    (fun w ->
      cover ("-0. from " ^ w.name) (reached && widening_name case = w.name))
    widenings;
  let floats, flags = compiled in
  let floats', flags' = eager case in
  List.iter2 (fun e y -> equal ~msg:"a float result" bits_t e y) floats' floats;
  List.iter2 (fun e y -> equal ~msg:"a flag" codes_t e y) flags' flags

let laws (module S : Nx.Devices) cs =
  Batch.each (call (module S)) (fun c compiled -> check c (compiled ())) cs
